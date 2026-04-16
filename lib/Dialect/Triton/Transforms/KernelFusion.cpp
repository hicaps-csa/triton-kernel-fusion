//===-- KernelFusion.cpp - Static inter-kernel fusion ---------------------===//
//
// This pass performs static inter-kernel fusion on a ModuleOp containing
// multiple tt.func kernels. It extracts affine access descriptors from
// tt.load / tt.store / tt.addptr chains, classifies block-level dependencies
// between producer-consumer kernel pairs, and fuses legal one-to-one pairs
// by cloning bodies and eliminating intermediate tensor materializations.
//
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Support/LLVM.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/Transforms/Passes.h"
#include "triton/Tools/Sys/GetEnv.hpp"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Debug.h"

namespace mlir::triton {

#define GEN_PASS_DEF_TRITONKERNELFUSION
#include "triton/Dialect/Triton/Transforms/Passes.h.inc"

#define DEBUG_TYPE "triton-kernel-fusion"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE "]: ")
#define LDBG(X) LLVM_DEBUG(DBGS() << X << "\n")

// Affine Expression Representation
namespace {

/// Represents a single dimension's affine coefficient:
///   value = sum_i (coeffs[i] * pid_i) + constant
/// where pid_i = tt.get_program_id(axis=i).
struct AffineCoeffs {
  /// Coefficient per program_id axis (up to 3 dimensions).
  SmallVector<int64_t, 3> pidCoeffs;
  /// Constant offset.
  int64_t constant = 0;
  /// Whether this expression is affine (if false, analysis skipped).
  bool isAffine = true;

  AffineCoeffs() { pidCoeffs.resize(3, 0); }

  bool operator==(const AffineCoeffs &other) const {
    return isAffine && other.isAffine && pidCoeffs == other.pidCoeffs &&
           constant == other.constant;
  }
  bool operator!=(const AffineCoeffs &other) const { return !(*this == other); }
};

/// Access descriptor: describes one memory access (load or store).
///   Idx(p) = { A*p + c + t | t in [0, tile) }
///
/// - base: the pointer argument (block argument identifying the tensor)
/// - strideCoeffs: per-dimension affine coefficients mapping pid -> start index
/// - offset: constant offset per dimension
/// - tileShape: size of the accessed tile per dimension
/// - opType: Load or Store
enum class AccessOpType { Load, Store };

struct AccessDescriptor {
  /// The base pointer value (should be a block argument to identify the
  /// tensor).
  Value base;
  /// Affine stride coefficients: strideCoeffs[dim] maps program IDs to the
  /// starting index for that tensor dimension.
  SmallVector<AffineCoeffs, 2> strideCoeffs;
  /// Tile shape per dimension.
  SmallVector<int64_t, 2> tileShape;
  /// Load or Store.
  AccessOpType opType;
  /// The operation that performs this access.
  Operation *op;
  /// For stores: the SSA value being stored.
  Value storedValue;

  bool isAffine() const {
    for (const auto &c : strideCoeffs)
      if (!c.isAffine)
        return false;
    return true;
  }
};

/// Classification of block dependency between a producer-consumer pair.
enum class DepKind {
  OneToOne,   // Identical access patterns → direct fusion.
  Shifted,    // Same stride, different offset.
  Broadcast,  // Producer has fewer dims.
  Reduction,  // Producer has more dims.
  ManyToMany, // General case.
  NonAffine   // Could not determine.
};

/// Extended dependency information carrying broadcast mapping details.
struct DependencyInfo {
  DepKind type = DepKind::NonAffine;
  /// For Broadcast: consumer grid dims with zero coefficient for the tensor.
  SmallVector<unsigned, 2> broadcastDims;
  /// For Broadcast: consumer grid dims that map to producer grid dims.
  /// mappedDims[i] is the consumer grid axis corresponding to producer axis i.
  SmallVector<unsigned, 2> mappedDims;
};

// Affine Index Extraction
/// Recursively walk the def-use chain of `val` and extract affine coefficients.
/// Returns AffineCoeffs with isAffine=false if extraction fails.
AffineCoeffs extractAffineCoeffs(Value val) {
  AffineCoeffs result;

  if (auto blockArg = dyn_cast<BlockArgument>(val)) {
    result.isAffine = false;
    return result;
  }

  Operation *defOp = val.getDefiningOp();
  if (!defOp) {
    result.isAffine = false;
    return result;
  }

  // Constant integer.
  if (auto constOp = dyn_cast<arith::ConstantOp>(defOp)) {
    if (auto intAttr = dyn_cast<IntegerAttr>(constOp.getValue())) {
      result.constant = intAttr.getInt();
      return result;
    }
    result.isAffine = false;
    return result;
  }

  // tt.get_program_id
  if (auto pidOp = dyn_cast<triton::GetProgramIdOp>(defOp)) {
    int axis = pidOp.getAxisAsInt();
    if (axis >= 0 && axis < 3) {
      result.pidCoeffs[axis] = 1;
      return result;
    }
    result.isAffine = false;
    return result;
  }

  // arith.muli
  if (auto mulOp = dyn_cast<arith::MulIOp>(defOp)) {
    auto lhs = extractAffineCoeffs(mulOp.getLhs());
    auto rhs = extractAffineCoeffs(mulOp.getRhs());
    if (!lhs.isAffine || !rhs.isAffine) {
      result.isAffine = false;
      return result;
    }
    // One side must be a pure constant for the result to remain affine.
    bool lhsIsConst =
        llvm::all_of(lhs.pidCoeffs, [](int64_t c) { return c == 0; });
    bool rhsIsConst =
        llvm::all_of(rhs.pidCoeffs, [](int64_t c) { return c == 0; });
    if (lhsIsConst) {
      // constant * rhs
      for (int i = 0; i < 3; ++i)
        result.pidCoeffs[i] = lhs.constant * rhs.pidCoeffs[i];
      result.constant = lhs.constant * rhs.constant;
      return result;
    }
    if (rhsIsConst) {
      // lhs * constant
      for (int i = 0; i < 3; ++i)
        result.pidCoeffs[i] = lhs.pidCoeffs[i] * rhs.constant;
      result.constant = lhs.constant * rhs.constant;
      return result;
    }
    // Both sides have pid terms → quadratic → not affine.
    result.isAffine = false;
    return result;
  }

  // arith.addi
  if (auto addOp = dyn_cast<arith::AddIOp>(defOp)) {
    auto lhs = extractAffineCoeffs(addOp.getLhs());
    auto rhs = extractAffineCoeffs(addOp.getRhs());
    if (!lhs.isAffine || !rhs.isAffine) {
      result.isAffine = false;
      return result;
    }
    for (int i = 0; i < 3; ++i)
      result.pidCoeffs[i] = lhs.pidCoeffs[i] + rhs.pidCoeffs[i];
    result.constant = lhs.constant + rhs.constant;
    return result;
  }

  // arith.subi
  if (auto subOp = dyn_cast<arith::SubIOp>(defOp)) {
    auto lhs = extractAffineCoeffs(subOp.getLhs());
    auto rhs = extractAffineCoeffs(subOp.getRhs());
    if (!lhs.isAffine || !rhs.isAffine) {
      result.isAffine = false;
      return result;
    }
    for (int i = 0; i < 3; ++i)
      result.pidCoeffs[i] = lhs.pidCoeffs[i] - rhs.pidCoeffs[i];
    result.constant = lhs.constant - rhs.constant;
    return result;
  }

  // arith.index_cast (pass through)
  if (auto castOp = dyn_cast<arith::IndexCastOp>(defOp)) {
    return extractAffineCoeffs(castOp.getIn());
  }

  // arith.extsi / arith.extui (pass through)
  if (auto extOp = dyn_cast<arith::ExtSIOp>(defOp)) {
    return extractAffineCoeffs(extOp.getIn());
  }
  if (auto extOp = dyn_cast<arith::ExtUIOp>(defOp)) {
    return extractAffineCoeffs(extOp.getIn());
  }

  // arith.trunci (pass through)
  if (auto truncOp = dyn_cast<arith::TruncIOp>(defOp)) {
    return extractAffineCoeffs(truncOp.getIn());
  }

  // tt.make_range: this represents the intra-block offset t ∈ [start, end).
  // We treat it as a tile dimension marker, not as an affine pid expression.
  // The caller handles tile shape extraction separately.
  if (isa<triton::MakeRangeOp>(defOp)) {
    // Return zero coefficients; the tile shape is extracted elsewhere.
    return result;
  }

  // tt.splat: a scalar splatted to tensor; pass through to the scalar source.
  if (auto splatOp = dyn_cast<triton::SplatOp>(defOp)) {
    return extractAffineCoeffs(splatOp.getSrc());
  }

  // tt.broadcast: pass through (shape change, but affine coefficients are
  // preserved from the source).
  if (auto broadcastOp = dyn_cast<triton::BroadcastOp>(defOp)) {
    return extractAffineCoeffs(broadcastOp.getSrc());
  }

  // tt.expand_dims: pass through.
  if (auto expandOp = dyn_cast<triton::ExpandDimsOp>(defOp)) {
    return extractAffineCoeffs(expandOp.getSrc());
  }

  // Everything else is non-affine.
  LDBG("Non-affine op encountered: " << defOp->getName());
  result.isAffine = false;
  return result;
}

// Access Descriptor Extraction
/// Walk the pointer operand chain (through tt.addptr, tt.splat, tt.broadcast,
/// tt.expand_dims) to find the base pointer and the offset expression. Returns
/// {base, offset} where base is the root pointer (ideally a function argument)
/// and offset is the integer offset.
std::pair<Value, Value> tracePointerBase(Value ptr) {
  while (true) {
    if (auto addPtrOp = ptr.getDefiningOp<triton::AddPtrOp>()) {
      ptr = addPtrOp.getPtr();
    } else if (auto splatOp = ptr.getDefiningOp<triton::SplatOp>()) {
      ptr = splatOp.getSrc();
    } else if (auto broadcastOp = ptr.getDefiningOp<triton::BroadcastOp>()) {
      ptr = broadcastOp.getSrc();
    } else if (auto expandOp = ptr.getDefiningOp<triton::ExpandDimsOp>()) {
      ptr = expandOp.getSrc();
    } else {
      break;
    }
  }
  return {ptr, nullptr};
}

/// Extract the full offset expression from a pointer chain:
/// addptr(addptr(base, off1), off2) → returns off1 + off2 collapsed.
Value getOffsetFromPtrChain(Value ptr) {
  SmallVector<Value, 4> offsets;
  while (auto addPtrOp = ptr.getDefiningOp<triton::AddPtrOp>()) {
    offsets.push_back(addPtrOp.getOffset());
    ptr = addPtrOp.getPtr();
  }
  if (offsets.empty())
    return nullptr;
  // For our analysis, we use the last (outermost) offset; the inner offsets
  // are folded by canonicalization before our pass runs (we run first).
  // Actually, we want the full composed offset. But for the initial
  // implementation, the outermost addptr's offset captures the full index
  // when canonicalize hasn't run yet. We analyze this single offset.
  // For multi-dimensional cases, the offset is typically a single expression:
  //   offs_m[:, None] * stride_m + offs_n[None, :]
  // We just analyze the coefficients of the final addptr offset.
  return offsets.front();
}

/// Extract tile shape from a MakeRangeOp found in the index computation.
/// Returns the range size (end - start).
int64_t extractTileSize(Value val) {
  if (!val)
    return -1;
  Operation *defOp = val.getDefiningOp();
  if (!defOp)
    return -1;

  if (auto rangeOp = dyn_cast<triton::MakeRangeOp>(defOp)) {
    return rangeOp.getEnd() - rangeOp.getStart();
  }

  // Check operands recursively for make_range.
  for (Value operand : defOp->getOperands()) {
    int64_t size = extractTileSize(operand);
    if (size > 0)
      return size;
  }
  return -1;
}

/// Collect all MakeRangeOps reachable from `val` and return their sizes.
void collectTileSizes(Value val, SmallVectorImpl<int64_t> &sizes,
                      SmallPtrSetImpl<Operation *> &visited) {
  if (!val)
    return;
  Operation *defOp = val.getDefiningOp();
  if (!defOp || !visited.insert(defOp).second)
    return;

  if (auto rangeOp = dyn_cast<triton::MakeRangeOp>(defOp)) {
    sizes.push_back(rangeOp.getEnd() - rangeOp.getStart());
    return;
  }

  for (Value operand : defOp->getOperands())
    collectTileSizes(operand, sizes, visited);
}

/// Build an AccessDescriptor for a load or store operation.
std::optional<AccessDescriptor> buildAccessDescriptor(Operation *op) {
  AccessDescriptor desc;
  desc.op = op;

  Value ptr;
  if (auto loadOp = dyn_cast<triton::LoadOp>(op)) {
    ptr = loadOp.getPtr();
    desc.opType = AccessOpType::Load;
  } else if (auto storeOp = dyn_cast<triton::StoreOp>(op)) {
    ptr = storeOp.getPtr();
    desc.opType = AccessOpType::Store;
    desc.storedValue = storeOp.getValue();
  } else {
    return std::nullopt;
  }

  // Trace to base pointer.
  auto [base, _] = tracePointerBase(ptr);
  desc.base = base;

  // Extract offset expression from the addptr chain.
  // Walk through addptr chain to get the offset.
  Value offset = nullptr;
  {
    Value p = ptr;
    if (auto addPtrOp = p.getDefiningOp<triton::AddPtrOp>()) {
      offset = addPtrOp.getOffset();
    }
  }

  if (!offset) {
    // No addptr → access at base pointer with zero offset.
    AffineCoeffs zeroCoeffs;
    desc.strideCoeffs.push_back(zeroCoeffs);
    desc.tileShape.push_back(1);
    return desc;
  }

  // Extract affine coefficients from the offset.
  AffineCoeffs coeffs = extractAffineCoeffs(offset);
  desc.strideCoeffs.push_back(coeffs);

  // Extract tile shapes from MakeRangeOps in the offset computation.
  SmallVector<int64_t, 2> tileSizes;
  SmallPtrSet<Operation *, 8> visited;
  collectTileSizes(offset, tileSizes, visited);

  if (tileSizes.empty()) {
    // Scalar access.
    desc.tileShape.push_back(1);
  } else {
    desc.tileShape = std::move(tileSizes);
  }

  return desc;
}

// Dependency Classification
/// Classify the dependency between a producer's store descriptor and a
/// consumer's load descriptor.
DepKind classifyDependency(const AccessDescriptor &producer,
                           const AccessDescriptor &consumer) {
  if (!producer.isAffine() || !consumer.isAffine())
    return DepKind::NonAffine;

  // Check stride coefficients.
  if (producer.strideCoeffs.size() != consumer.strideCoeffs.size())
    return DepKind::ManyToMany;

  bool allStridesEqual = true;
  bool allOffsetsEqual = true;
  for (size_t i = 0; i < producer.strideCoeffs.size(); ++i) {
    const auto &pc = producer.strideCoeffs[i];
    const auto &cc = consumer.strideCoeffs[i];
    if (pc.pidCoeffs != cc.pidCoeffs)
      allStridesEqual = false;
    if (pc.constant != cc.constant)
      allOffsetsEqual = false;
  }

  // Check tile shapes.
  bool allTilesEqual = (producer.tileShape == consumer.tileShape);

  if (allStridesEqual && allOffsetsEqual && allTilesEqual)
    return DepKind::OneToOne;
  if (allStridesEqual && !allOffsetsEqual)
    return DepKind::Shifted;

  return DepKind::ManyToMany;
}

/// Extended dependency classification that also detects Broadcast patterns.
/// Returns a DependencyInfo with broadcast/mapped dims populated.
DependencyInfo classifyDependencyEx(const AccessDescriptor &producer,
                                    const AccessDescriptor &consumer) {
  DependencyInfo info;

  if (!producer.isAffine() || !consumer.isAffine()) {
    info.type = DepKind::NonAffine;
    return info;
  }

  // First try the simple classification.
  if (producer.strideCoeffs.size() == consumer.strideCoeffs.size()) {
    DepKind simple = classifyDependency(producer, consumer);
    info.type = simple;
    if (simple == DepKind::OneToOne) {
      // For OneToOne, all dims are mapped 1:1.
      for (unsigned i = 0; i < producer.strideCoeffs.size(); ++i)
        info.mappedDims.push_back(i);
    }
    return info;
  }

  // Broadcast check: both have a single strideCoeffs entry (1D analysis),
  // but the consumer's pidCoeffs uses different/more axes than the producer.
  // Detect which consumer pid axes are "active" vs "zero" for this tensor.
  if (producer.strideCoeffs.size() == 1 && consumer.strideCoeffs.size() == 1) {
    const auto &pc = producer.strideCoeffs[0];
    const auto &cc = consumer.strideCoeffs[0];

    // Find which pid axes the consumer uses (non-zero coeff).
    SmallVector<unsigned, 3> consumerActiveAxes;
    SmallVector<unsigned, 3> consumerZeroAxes;
    for (unsigned axis = 0; axis < 3; ++axis) {
      if (cc.pidCoeffs[axis] != 0)
        consumerActiveAxes.push_back(axis);
      else if (pc.pidCoeffs[axis] == 0)
        consumerZeroAxes.push_back(axis); // zero in both
    }

    // Find which pid axes the producer uses.
    SmallVector<unsigned, 3> producerActiveAxes;
    for (unsigned axis = 0; axis < 3; ++axis) {
      if (pc.pidCoeffs[axis] != 0)
        producerActiveAxes.push_back(axis);
    }

    // Broadcast: consumer has strictly more active axes, and the producer's
    // active axes are a subset of the consumer's active axes.
    // The "broadcast dims" are the consumer axes not used by the producer.
    if (!producerActiveAxes.empty() &&
        consumerActiveAxes.size() > producerActiveAxes.size()) {
      bool producerSubset = true;
      for (unsigned pAxis : producerActiveAxes) {
        if (!llvm::is_contained(consumerActiveAxes, pAxis)) {
          producerSubset = false;
          break;
        }
      }
      if (producerSubset) {
        // Check that coefficients match on the mapped axes.
        bool coeffsMatch = true;
        for (unsigned pAxis : producerActiveAxes) {
          if (pc.pidCoeffs[pAxis] != cc.pidCoeffs[pAxis]) {
            coeffsMatch = false;
            break;
          }
        }
        if (coeffsMatch && pc.constant == cc.constant) {
          info.type = DepKind::Broadcast;
          info.mappedDims.assign(producerActiveAxes.begin(),
                                 producerActiveAxes.end());
          for (unsigned cAxis : consumerActiveAxes) {
            if (!llvm::is_contained(producerActiveAxes, cAxis))
              info.broadcastDims.push_back(cAxis);
          }
          return info;
        }
      }
    }
  }

  info.type = DepKind::ManyToMany;
  return info;
}

// Legality Checks
/// Attribute name for tensor identity across kernel boundaries.
/// Each function argument is annotated with tt.arg_alias = <id> where <id>
/// is the index of the corresponding parameter in the orchestration function.
static constexpr StringRef kArgAliasAttr = "tt.arg_alias";

/// Read the tt.arg_alias attribute from a function argument. Returns
/// std::nullopt if the attribute is not present.
std::optional<unsigned> getArgAlias(triton::FuncOp func, unsigned argIdx) {
  if (auto attr = func.getArgAttrOfType<IntegerAttr>(argIdx, kArgAliasAttr))
    return attr.getInt();
  return std::nullopt;
}

/// Build a map from argument index to alias ID for a function.
DenseMap<unsigned, unsigned> buildArgToAliasMap(triton::FuncOp func) {
  DenseMap<unsigned, unsigned> map;
  for (unsigned i = 0; i < func.getNumArguments(); ++i) {
    if (auto alias = getArgAlias(func, i))
      map[i] = *alias;
  }
  return map;
}

/// Build a map from alias ID to argument index for a function.
DenseMap<unsigned, unsigned> buildAliasToArgMap(triton::FuncOp func) {
  DenseMap<unsigned, unsigned> map;
  for (unsigned i = 0; i < func.getNumArguments(); ++i) {
    if (auto alias = getArgAlias(func, i))
      map[*alias] = i;
  }
  return map;
}

/// Check if a function contains atomic operations.
bool containsAtomics(triton::FuncOp func) {
  bool found = false;
  func.walk([&](Operation *op) {
    if (isa<triton::AtomicRMWOp, triton::AtomicCASOp>(op))
      found = true;
  });
  return found;
}

/// Collect all access descriptors from a function.
SmallVector<AccessDescriptor, 4> collectAccessDescriptors(triton::FuncOp func) {
  SmallVector<AccessDescriptor, 4> descriptors;
  func.walk([&](Operation *op) {
    if (isa<triton::LoadOp, triton::StoreOp>(op)) {
      if (auto desc = buildAccessDescriptor(op))
        descriptors.push_back(*desc);
    }
  });
  return descriptors;
}

/// Build a map from base pointer values to their function argument index.
DenseMap<Value, unsigned> buildBaseToArgIdxMap(triton::FuncOp func) {
  DenseMap<Value, unsigned> map;
  Block &entryBlock = func.getBody().front();
  for (unsigned i = 0; i < entryBlock.getNumArguments(); ++i) {
    map[entryBlock.getArgument(i)] = i;
  }
  return map;
}

/// Check for WAW conflicts using alias-based matching.
/// Conservative: if any two stores in different functions write to
/// the same alias ID, reject.
bool hasWAWConflict(const SmallVector<AccessDescriptor, 4> &descs1,
                    const SmallVector<AccessDescriptor, 4> &descs2,
                    const DenseMap<Value, unsigned> &baseToArgIdx1,
                    const DenseMap<Value, unsigned> &baseToArgIdx2,
                    const DenseMap<unsigned, unsigned> &argToAlias1,
                    const DenseMap<unsigned, unsigned> &argToAlias2) {
  for (const auto &s1 : descs1) {
    if (s1.opType != AccessOpType::Store)
      continue;
    auto it1 = baseToArgIdx1.find(s1.base);
    if (it1 == baseToArgIdx1.end())
      continue;
    auto alias1It = argToAlias1.find(it1->second);
    if (alias1It == argToAlias1.end())
      continue;

    for (const auto &s2 : descs2) {
      if (s2.opType != AccessOpType::Store)
        continue;
      auto it2 = baseToArgIdx2.find(s2.base);
      if (it2 == baseToArgIdx2.end())
        continue;
      auto alias2It = argToAlias2.find(it2->second);
      if (alias2It == argToAlias2.end())
        continue;

      if (alias1It->second == alias2It->second) {
        if (!s1.isAffine() || !s2.isAffine())
          return true;
        if (s1.strideCoeffs == s2.strideCoeffs)
          return true;
      }
    }
  }
  return false;
}

// Bipartite Data-Flow Graph
/// A data node in the bipartite graph represents a tensor identified by its
/// alias ID (the orchestration function parameter index).
struct DataNode {
  unsigned aliasId;
  SmallVector<unsigned, 1> producerKernels;
  SmallVector<unsigned, 2> consumerKernels;
};

/// A computation node represents a kernel function.
struct ComputationNode {
  triton::FuncOp func;
  SmallVector<AccessDescriptor, 4> descriptors;
  DenseMap<Value, unsigned> baseToArgIdx;
  DenseMap<unsigned, unsigned> argToAlias; // arg position → alias ID
  DenseMap<unsigned, unsigned> aliasToArg; // alias ID → arg position
  bool erased = false; // Set when this node is consumed by a merge.
};

/// The bipartite data-flow graph G = (V_D ∪ V_K, E).
struct BipartiteDAG {
  DenseMap<unsigned, DataNode> dataNodes; // alias ID → DataNode
  SmallVector<ComputationNode, 4> compNodes;

  /// Get or create a data node for the given alias ID.
  DataNode &getOrCreateDataNode(unsigned aliasId) {
    auto it = dataNodes.find(aliasId);
    if (it != dataNodes.end())
      return it->second;
    DataNode &node = dataNodes[aliasId];
    node.aliasId = aliasId;
    return node;
  }

  /// Compute the outdegree of a data node: the number of distinct
  /// non-erased computation nodes that consume it.
  unsigned outdegree(unsigned aliasId) const {
    auto it = dataNodes.find(aliasId);
    if (it == dataNodes.end())
      return 0;
    unsigned count = 0;
    for (unsigned idx : it->second.consumerKernels) {
      if (!compNodes[idx].erased)
        ++count;
    }
    return count;
  }

  /// Return true if a data node is "intermediate": has at least one
  /// non-erased producer AND at least one non-erased consumer.
  bool isIntermediate(unsigned aliasId) const {
    auto it = dataNodes.find(aliasId);
    if (it == dataNodes.end())
      return false;
    bool hasProducer = false, hasConsumer = false;
    for (unsigned idx : it->second.producerKernels) {
      if (!compNodes[idx].erased) {
        hasProducer = true;
        break;
      }
    }
    for (unsigned idx : it->second.consumerKernels) {
      if (!compNodes[idx].erased) {
        hasConsumer = true;
        break;
      }
    }
    return hasProducer && hasConsumer;
  }
};

/// Build the bipartite DAG from the module.
BipartiteDAG buildBipartiteDAG(ModuleOp moduleOp) {
  BipartiteDAG dag;

  // Collect all kernel functions in module order.
  SmallVector<triton::FuncOp, 4> kernels;
  moduleOp.walk([&](triton::FuncOp func) { kernels.push_back(func); });

  for (auto func : kernels) {
    unsigned compIdx = dag.compNodes.size();
    ComputationNode &cn = dag.compNodes.emplace_back();
    cn.func = func;
    cn.descriptors = collectAccessDescriptors(func);
    cn.baseToArgIdx = buildBaseToArgIdxMap(func);
    cn.argToAlias = buildArgToAliasMap(func);
    cn.aliasToArg = buildAliasToArgMap(func);

    // Build edges from accesses.
    for (const auto &desc : cn.descriptors) {
      auto argIdxIt = cn.baseToArgIdx.find(desc.base);
      if (argIdxIt == cn.baseToArgIdx.end())
        continue;
      auto aliasIt = cn.argToAlias.find(argIdxIt->second);
      if (aliasIt == cn.argToAlias.end())
        continue;
      unsigned aliasId = aliasIt->second;
      DataNode &dn = dag.getOrCreateDataNode(aliasId);

      if (desc.opType == AccessOpType::Store) {
        // Edge: computation → data (this kernel writes this tensor).
        if (!llvm::is_contained(dn.producerKernels, compIdx))
          dn.producerKernels.push_back(compIdx);
      } else {
        // Edge: data → computation (this kernel reads this tensor).
        if (!llvm::is_contained(dn.consumerKernels, compIdx))
          dn.consumerKernels.push_back(compIdx);
      }
    }
  }

  return dag;
}

// Intermediate Tensor Detection (Alias-Based)
/// Represents a matched producer-store / consumer-load pair on the same
/// intermediate tensor, identified by alias ID.
struct IntermediateTensorMatch {
  unsigned aliasId;        // Orchestration-level tensor identity.
  unsigned producerArgIdx; // Arg index in producer function.
  unsigned consumerArgIdx; // Arg index in consumer function.
  AccessDescriptor producerStore;
  AccessDescriptor consumerLoad;
  DependencyInfo depInfo; // Extended dependency info (OneToOne or Broadcast).
};

/// Find intermediate tensors between two computation nodes using alias IDs.
/// Accepts both OneToOne and Broadcast dependencies.
SmallVector<IntermediateTensorMatch, 2>
findIntermediateTensors(const ComputationNode &prodNode,
                        const ComputationNode &consNode) {
  SmallVector<IntermediateTensorMatch, 2> matches;

  for (const auto &store : prodNode.descriptors) {
    if (store.opType != AccessOpType::Store)
      continue;
    auto prodArgIt = prodNode.baseToArgIdx.find(store.base);
    if (prodArgIt == prodNode.baseToArgIdx.end())
      continue;
    auto prodAliasIt = prodNode.argToAlias.find(prodArgIt->second);
    if (prodAliasIt == prodNode.argToAlias.end())
      continue;
    unsigned aliasId = prodAliasIt->second;

    // Find a consumer load on the same alias ID.
    for (const auto &load : consNode.descriptors) {
      if (load.opType != AccessOpType::Load)
        continue;
      auto consArgIt = consNode.baseToArgIdx.find(load.base);
      if (consArgIt == consNode.baseToArgIdx.end())
        continue;
      auto consAliasIt = consNode.argToAlias.find(consArgIt->second);
      if (consAliasIt == consNode.argToAlias.end())
        continue;

      if (consAliasIt->second == aliasId) {
        auto depInfo = classifyDependencyEx(store, load);
        if (depInfo.type == DepKind::OneToOne ||
            depInfo.type == DepKind::Broadcast) {
          IntermediateTensorMatch m;
          m.aliasId = aliasId;
          m.producerArgIdx = prodArgIt->second;
          m.consumerArgIdx = consArgIt->second;
          m.producerStore = store;
          m.consumerLoad = load;
          m.depInfo = depInfo;
          matches.push_back(m);
          LDBG("  Found intermediate tensor alias="
               << aliasId << " (prod arg " << prodArgIt->second << ", cons arg "
               << consArgIt->second << ") with "
               << (depInfo.type == DepKind::OneToOne ? "OneToOne" : "Broadcast")
               << " dependency");
        } else {
          LDBG("  Intermediate tensor alias="
               << aliasId
               << " has non-fusible dep: " << static_cast<int>(depInfo.type));
        }
      }
    }
  }

  return matches;
}

// Fusion Transform (Alias-Based)
/// Fuse two kernel functions into one. Arguments are deduplicated by alias ID.
/// Intermediate tensor stores are eliminated; loads are replaced by SSA value
/// forwarding.
/// Returns the fused function, or nullptr if fusion fails.
triton::FuncOp
fuseKernels(const ComputationNode &prodNode, const ComputationNode &consNode,
            const SmallVector<IntermediateTensorMatch, 2> &matches,
            ModuleOp moduleOp) {
  triton::FuncOp producer = prodNode.func;
  triton::FuncOp consumer = consNode.func;
  MLIRContext *ctx = moduleOp.getContext();
  OpBuilder builder(ctx);

  auto prodArgTypes = producer.getArgumentTypes();
  auto consArgTypes = consumer.getArgumentTypes();

  // Collect alias IDs of intermediate tensors being eliminated.
  DenseSet<unsigned> intermediateAliases;
  for (const auto &m : matches)
    intermediateAliases.insert(m.aliasId);

  // Build the fused argument list by alias ID deduplication.
  // Start with all producer args.
  SmallVector<Type, 16> fusedArgTypes(prodArgTypes.begin(), prodArgTypes.end());
  // Track alias ID → fused arg position.
  DenseMap<unsigned, unsigned> aliasTofusedIdx;
  for (unsigned i = 0; i < producer.getNumArguments(); ++i) {
    if (auto alias = getArgAlias(producer, i))
      aliasTofusedIdx[*alias] = i;
  }

  // Map from consumer arg index to fused arg index.
  DenseMap<unsigned, unsigned> consArgToFusedArgMap;
  // Track alias IDs for new arguments.
  SmallVector<std::pair<unsigned, unsigned>, 4> newFusedArgAliases;
  // Start with producer arg aliases.
  for (unsigned i = 0; i < producer.getNumArguments(); ++i) {
    if (auto alias = getArgAlias(producer, i))
      newFusedArgAliases.push_back({i, *alias});
  }

  for (unsigned i = 0; i < consArgTypes.size(); ++i) {
    auto consAlias = getArgAlias(consumer, i);
    if (!consAlias) {
      // No alias annotation; add as new arg.
      consArgToFusedArgMap[i] = fusedArgTypes.size();
      fusedArgTypes.push_back(consArgTypes[i]);
      continue;
    }

    auto existingIt = aliasTofusedIdx.find(*consAlias);
    if (existingIt != aliasTofusedIdx.end()) {
      // This alias already exists in the fused args (from producer).
      consArgToFusedArgMap[i] = existingIt->second;
    } else {
      // New alias not seen in producer; add it.
      unsigned newIdx = fusedArgTypes.size();
      consArgToFusedArgMap[i] = newIdx;
      aliasTofusedIdx[*consAlias] = newIdx;
      newFusedArgAliases.push_back({newIdx, *consAlias});
      fusedArgTypes.push_back(consArgTypes[i]);
    }
  }

  // Create the fused function.
  auto fusedFuncType =
      FunctionType::get(ctx, fusedArgTypes, producer.getResultTypes());
  std::string fusedName = producer.getName().str();

  SmallVector<NamedAttribute, 4> fusedAttrs;
  for (auto attr : producer->getAttrs()) {
    if (attr.getName() == SymbolTable::getSymbolAttrName() ||
        attr.getName() == producer.getFunctionTypeAttrName() ||
        attr.getName().strref().starts_with("arg"))
      continue;
    fusedAttrs.push_back(attr);
  }

  builder.setInsertionPointAfter(consumer);
  auto fusedFunc = triton::FuncOp::create(builder, producer.getLoc(), fusedName,
                                          fusedFuncType);
  for (auto attr : fusedAttrs)
    fusedFunc->setAttr(attr.getName(), attr.getValue());
  if (producer.isPublic())
    fusedFunc.setPublic();

  // Propagate tt.arg_alias to fused function arguments.
  auto i32Ty = IntegerType::get(ctx, 32);
  for (auto [fusedIdx, aliasId] : newFusedArgAliases)
    fusedFunc.setArgAttr(fusedIdx, kArgAliasAttr,
                         IntegerAttr::get(i32Ty, aliasId));

  // Create entry block.
  Block *entryBlock = fusedFunc.addEntryBlock();
  builder.setInsertionPointToStart(entryBlock);

  // --- Clone producer body ---
  IRMapping prodMapping;
  Block &prodEntry = producer.getBody().front();
  for (unsigned i = 0; i < prodEntry.getNumArguments(); ++i)
    prodMapping.map(prodEntry.getArgument(i), entryBlock->getArgument(i));

  // Determine if any match is a broadcast fusion (for PID remapping).
  bool hasBroadcast = false;
  DenseMap<unsigned, DependencyInfo> aliasToDep; // alias → dep info
  for (const auto &m : matches) {
    aliasToDep[m.aliasId] = m.depInfo;
    if (m.depInfo.type == DepKind::Broadcast)
      hasBroadcast = true;
  }

  // Build a PID axis remapping for broadcast fusion.
  // For broadcast: producer's axis j maps to consumer's mappedDims[j].
  // We use the first broadcast match to determine the mapping.
  DenseMap<unsigned, unsigned> pidAxisRemap; // producer axis → fused axis
  if (hasBroadcast) {
    for (const auto &m : matches) {
      if (m.depInfo.type == DepKind::Broadcast) {
        // The mapped dims tell us which consumer axes correspond to
        // which producer axes. For a 1D producer → 2D consumer case,
        // producer axis 0 maps to consumer axis mappedDims[0].
        // We find producer's active axes and map them.
        const auto &pc = m.producerStore.strideCoeffs[0];
        unsigned prodAxisIdx = 0;
        for (unsigned axis = 0; axis < 3; ++axis) {
          if (pc.pidCoeffs[axis] != 0) {
            if (prodAxisIdx < m.depInfo.mappedDims.size())
              pidAxisRemap[axis] = m.depInfo.mappedDims[prodAxisIdx];
            ++prodAxisIdx;
          }
        }
        break; // Use first broadcast match for PID remapping.
      }
    }
  }

  DenseMap<unsigned, Value> intermediateValues; // alias ID → stored SSA value

  for (auto &op : prodEntry.without_terminator()) {
    bool isIntermediateStore = false;
    if (auto storeOp = dyn_cast<triton::StoreOp>(&op)) {
      auto [base, _] = tracePointerBase(storeOp.getPtr());
      for (const auto &m : matches) {
        if (base == prodEntry.getArgument(m.producerArgIdx)) {
          Value storedVal = storeOp.getValue();
          Value mappedVal = prodMapping.lookupOrDefault(storedVal);
          intermediateValues[m.aliasId] = mappedVal;
          isIntermediateStore = true;
          LDBG("Skipping intermediate store at alias " << m.aliasId);
          break;
        }
      }
    }
    if (!isIntermediateStore) {
      Operation *cloned = builder.clone(op, prodMapping);
      // PID remapping for broadcast fusion: rewrite get_program_id axes.
      if (hasBroadcast) {
        if (auto pidOp = dyn_cast<triton::GetProgramIdOp>(cloned)) {
          unsigned origAxis = pidOp.getAxisAsInt();
          auto remapIt = pidAxisRemap.find(origAxis);
          if (remapIt != pidAxisRemap.end() && remapIt->second != origAxis) {
            auto newPidOp = triton::GetProgramIdOp::create(
                builder, pidOp.getLoc(), remapIt->second);
            pidOp.replaceAllUsesWith(newPidOp.getResult());
            pidOp.erase();
          }
        }
      }
    }
  }

  // --- Clone consumer body ---
  IRMapping consMapping;
  Block &consEntry = consumer.getBody().front();
  for (unsigned i = 0; i < consEntry.getNumArguments(); ++i) {
    unsigned fusedIdx = consArgToFusedArgMap[i];
    consMapping.map(consEntry.getArgument(i),
                    entryBlock->getArgument(fusedIdx));
  }

  for (auto &op : consEntry.without_terminator()) {
    bool isIntermediateLoad = false;
    if (auto loadOp = dyn_cast<triton::LoadOp>(&op)) {
      auto [base, _] = tracePointerBase(loadOp.getPtr());
      for (const auto &m : matches) {
        if (base == consEntry.getArgument(m.consumerArgIdx)) {
          auto it = intermediateValues.find(m.aliasId);
          if (it != intermediateValues.end()) {
            Value producerSSA = it->second;
            auto producerType =
                dyn_cast<RankedTensorType>(producerSSA.getType());
            auto consumerType = dyn_cast<RankedTensorType>(loadOp.getType());

            if (producerType && consumerType && producerType != consumerType &&
                m.depInfo.type == DepKind::Broadcast) {
              // Broadcast: insert expand_dims + broadcast to match shapes.
              Value current = producerSSA;
              auto consumerShape = consumerType.getShape();
              auto elemType = producerType.getElementType();
              auto producerRank = producerType.getRank();

              // Insert expand_dims for each broadcast dimension.
              // The broadcast dims are indices in the consumer's shape
              // where the producer does not contribute.
              // We need to expand producer from rank R to rank
              // R+|broadcastDims|.
              SmallVector<int64_t, 4> expandedShape(
                  producerType.getShape().begin(),
                  producerType.getShape().end());

              // Sort broadcast dims and insert size-1 dimensions.
              SmallVector<unsigned, 2> sortedBroadcastDims(
                  m.depInfo.broadcastDims.begin(),
                  m.depInfo.broadcastDims.end());
              llvm::sort(sortedBroadcastDims);

              for (unsigned i = 0; i < sortedBroadcastDims.size(); ++i) {
                unsigned insertAt = sortedBroadcastDims[i];
                // Clamp insertAt to current shape size.
                if (insertAt > expandedShape.size())
                  insertAt = expandedShape.size();
                expandedShape.insert(expandedShape.begin() + insertAt, 1);
                auto expandedType =
                    RankedTensorType::get(expandedShape, elemType);
                current = triton::ExpandDimsOp::create(
                    builder, loadOp.getLoc(), expandedType, current, insertAt);
              }

              // Broadcast to the full consumer shape.
              if (current.getType() != consumerType) {
                current = triton::BroadcastOp::create(builder, loadOp.getLoc(),
                                                      consumerType, current);
              }
              consMapping.map(loadOp.getResult(), current);
            } else {
              // OneToOne: direct SSA forwarding.
              consMapping.map(loadOp.getResult(), producerSSA);
            }
            isIntermediateLoad = true;
            LDBG("Replacing intermediate load at alias "
                 << m.aliasId << " with forwarded SSA value"
                 << (m.depInfo.type == DepKind::Broadcast ? " (broadcast)"
                                                          : ""));
            break;
          }
        }
      }
    }
    if (!isIntermediateLoad)
      builder.clone(op, consMapping);
  }

  // Clone the consumer's return terminator.
  Block &consBlock = consumer.getBody().front();
  if (auto retOp = dyn_cast<triton::ReturnOp>(consBlock.getTerminator()))
    builder.clone(*retOp, consMapping);
  else
    triton::ReturnOp::create(builder, consumer.getLoc());

  return fusedFunc;
}

// Cost Model
/// Simple fusion profitability estimator based on memory savings and
/// register pressure heuristic.
struct FusionCost {
  int64_t memBytesSaved = 0;
  int64_t estRegsFused = 0;
  int64_t estRegsUnfused = 0;
  bool profitable = true;
};

/// Count arithmetic, load, and store operations as a rough register proxy.
static int64_t countOpsHeuristic(triton::FuncOp func) {
  int64_t count = 0;
  func.walk([&](Operation *op) {
    if (isa<arith::AddIOp, arith::MulIOp, arith::SubIOp, arith::AddFOp,
            arith::MulFOp, arith::SubFOp, arith::DivFOp, arith::CmpIOp,
            arith::CmpFOp, arith::SelectOp, arith::MaximumFOp,
            arith::MinimumFOp>(op) ||
        isa<triton::LoadOp, triton::StoreOp>(op))
      ++count;
  });
  return count;
}

/// Estimate element size in bytes for a type.
static int64_t getElementSizeBytes(Type ty) {
  if (auto floatTy = dyn_cast<FloatType>(ty))
    return floatTy.getWidth() / 8;
  if (auto intTy = dyn_cast<IntegerType>(ty))
    return (intTy.getWidth() + 7) / 8;
  return 4; // default
}

FusionCost
estimateFusionCost(triton::FuncOp producer, triton::FuncOp consumer,
                   const SmallVector<IntermediateTensorMatch, 2> &intermediates,
                   int maxRegsPerThread = 255) {
  FusionCost cost;

  // Memory savings: for each intermediate, we save one store + one load.
  for (const auto &m : intermediates) {
    int64_t tileElems = 1;
    for (auto s : m.producerStore.tileShape)
      tileElems *= s;
    Type elemType;
    if (auto tensorTy =
            dyn_cast<RankedTensorType>(m.producerStore.storedValue.getType()))
      elemType = tensorTy.getElementType();
    else
      elemType = m.producerStore.storedValue.getType();
    int64_t elemBytes = getElementSizeBytes(elemType);
    cost.memBytesSaved += tileElems * elemBytes * 2; // store + load
  }

  // Register pressure heuristic.
  int64_t regsP = countOpsHeuristic(producer);
  int64_t regsC = countOpsHeuristic(consumer);
  cost.estRegsUnfused = std::max(regsP, regsC);
  cost.estRegsFused =
      regsP + regsC - static_cast<int64_t>(intermediates.size()) * 2;

  // Profitability: must save memory, and fused regs must not explode.
  cost.profitable = cost.memBytesSaved > 0 &&
                    cost.estRegsFused <= maxRegsPerThread &&
                    cost.estRegsFused <= 3 * cost.estRegsUnfused;

  return cost;
}

// Horizontal Fusion
/// Check if there is a data-flow path from one computation node to another
/// through the DAG (BFS through output tensors → consumers).
bool hasPath(const BipartiteDAG &dag, unsigned fromIdx, unsigned toIdx) {
  DenseSet<unsigned> visited;
  SmallVector<unsigned, 4> worklist;
  worklist.push_back(fromIdx);
  visited.insert(fromIdx);

  while (!worklist.empty()) {
    unsigned curr = worklist.pop_back_val();
    const auto &cn = dag.compNodes[curr];
    // Walk all stores to find output data nodes.
    for (const auto &desc : cn.descriptors) {
      if (desc.opType != AccessOpType::Store)
        continue;
      auto argIt = cn.baseToArgIdx.find(desc.base);
      if (argIt == cn.baseToArgIdx.end())
        continue;
      auto aliasIt = cn.argToAlias.find(argIt->second);
      if (aliasIt == cn.argToAlias.end())
        continue;
      unsigned aliasId = aliasIt->second;

      auto dataIt = dag.dataNodes.find(aliasId);
      if (dataIt == dag.dataNodes.end())
        continue;
      for (unsigned consumerIdx : dataIt->second.consumerKernels) {
        if (dag.compNodes[consumerIdx].erased)
          continue;
        if (consumerIdx == toIdx)
          return true;
        if (visited.insert(consumerIdx).second)
          worklist.push_back(consumerIdx);
      }
    }
  }
  return false;
}

/// Horizontal fusion candidate: two independent kernels sharing an input.
struct HorizontalCandidate {
  unsigned kernel1Idx;
  unsigned kernel2Idx;
  SmallVector<unsigned, 1> sharedInputAliases;
};

/// Find pairs of independent computation nodes that share at least one
/// input data node with identical access descriptors.
SmallVector<HorizontalCandidate, 2>
findHorizontalCandidates(const BipartiteDAG &dag) {
  SmallVector<HorizontalCandidate, 2> result;

  for (const auto &[aliasId, dataNode] : dag.dataNodes) {
    // Need at least 2 non-erased consumers.
    SmallVector<unsigned, 4> activeConsumers;
    for (unsigned idx : dataNode.consumerKernels) {
      if (!dag.compNodes[idx].erased)
        activeConsumers.push_back(idx);
    }
    if (activeConsumers.size() < 2)
      continue;

    for (size_t i = 0; i < activeConsumers.size(); ++i) {
      for (size_t j = i + 1; j < activeConsumers.size(); ++j) {
        unsigned c1 = activeConsumers[i];
        unsigned c2 = activeConsumers[j];

        // Independence check: no path in either direction.
        if (hasPath(dag, c1, c2) || hasPath(dag, c2, c1))
          continue;

        // Find load descriptors for the shared alias in both kernels.
        const AccessDescriptor *desc1 = nullptr;
        const AccessDescriptor *desc2 = nullptr;
        for (const auto &d : dag.compNodes[c1].descriptors) {
          if (d.opType != AccessOpType::Load)
            continue;
          auto argIt = dag.compNodes[c1].baseToArgIdx.find(d.base);
          if (argIt == dag.compNodes[c1].baseToArgIdx.end())
            continue;
          auto alIt = dag.compNodes[c1].argToAlias.find(argIt->second);
          if (alIt != dag.compNodes[c1].argToAlias.end() &&
              alIt->second == aliasId) {
            desc1 = &d;
            break;
          }
        }
        for (const auto &d : dag.compNodes[c2].descriptors) {
          if (d.opType != AccessOpType::Load)
            continue;
          auto argIt = dag.compNodes[c2].baseToArgIdx.find(d.base);
          if (argIt == dag.compNodes[c2].baseToArgIdx.end())
            continue;
          auto alIt = dag.compNodes[c2].argToAlias.find(argIt->second);
          if (alIt != dag.compNodes[c2].argToAlias.end() &&
              alIt->second == aliasId) {
            desc2 = &d;
            break;
          }
        }

        if (!desc1 || !desc2)
          continue;

        // Identical access descriptors for the shared input.
        if (desc1->strideCoeffs != desc2->strideCoeffs)
          continue;
        if (desc1->tileShape != desc2->tileShape)
          continue;

        result.push_back({c1, c2, {aliasId}});
      }
    }
  }
  return result;
}

/// Fuse two independent kernels horizontally. Both kernels' stores are kept.
/// Shared input loads are deduplicated: kernel2's load is replaced with
/// kernel1's already-loaded value.
/// Returns the fused function, or nullptr on failure.
triton::FuncOp fuseHorizontal(const ComputationNode &node1,
                              const ComputationNode &node2,
                              const SmallVector<unsigned, 1> &sharedAliases,
                              ModuleOp moduleOp) {
  triton::FuncOp fn1 = node1.func;
  triton::FuncOp fn2 = node2.func;
  MLIRContext *ctx = moduleOp.getContext();
  OpBuilder builder(ctx);

  auto fn1ArgTypes = fn1.getArgumentTypes();
  auto fn2ArgTypes = fn2.getArgumentTypes();

  // Argument deduplication by alias (same logic as vertical fusion).
  SmallVector<Type, 16> fusedArgTypes(fn1ArgTypes.begin(), fn1ArgTypes.end());
  DenseMap<unsigned, unsigned> aliasTofusedIdx;
  for (unsigned i = 0; i < fn1.getNumArguments(); ++i) {
    if (auto alias = getArgAlias(fn1, i))
      aliasTofusedIdx[*alias] = i;
  }

  DenseMap<unsigned, unsigned> fn2ArgToFusedArgMap;
  SmallVector<std::pair<unsigned, unsigned>, 4> newFusedArgAliases;
  for (unsigned i = 0; i < fn1.getNumArguments(); ++i) {
    if (auto alias = getArgAlias(fn1, i))
      newFusedArgAliases.push_back({i, *alias});
  }

  for (unsigned i = 0; i < fn2ArgTypes.size(); ++i) {
    auto fn2Alias = getArgAlias(fn2, i);
    if (!fn2Alias) {
      fn2ArgToFusedArgMap[i] = fusedArgTypes.size();
      fusedArgTypes.push_back(fn2ArgTypes[i]);
      continue;
    }
    auto existingIt = aliasTofusedIdx.find(*fn2Alias);
    if (existingIt != aliasTofusedIdx.end()) {
      fn2ArgToFusedArgMap[i] = existingIt->second;
    } else {
      unsigned newIdx = fusedArgTypes.size();
      fn2ArgToFusedArgMap[i] = newIdx;
      aliasTofusedIdx[*fn2Alias] = newIdx;
      newFusedArgAliases.push_back({newIdx, *fn2Alias});
      fusedArgTypes.push_back(fn2ArgTypes[i]);
    }
  }

  // Create fused function.
  auto fusedFuncType =
      FunctionType::get(ctx, fusedArgTypes, fn1.getResultTypes());
  std::string fusedName = fn1.getName().str() + "_h_" + fn2.getName().str();

  builder.setInsertionPointAfter(fn2);
  auto fusedFunc =
      triton::FuncOp::create(builder, fn1.getLoc(), fusedName, fusedFuncType);
  if (fn1.isPublic())
    fusedFunc.setPublic();

  auto i32Ty = IntegerType::get(ctx, 32);
  for (auto [fusedIdx, aliasId] : newFusedArgAliases)
    fusedFunc.setArgAttr(fusedIdx, kArgAliasAttr,
                         IntegerAttr::get(i32Ty, aliasId));

  Block *entryBlock = fusedFunc.addEntryBlock();
  builder.setInsertionPointToStart(entryBlock);

  // Build set of shared alias IDs for load dedup.
  DenseSet<unsigned> sharedAliasSet(sharedAliases.begin(), sharedAliases.end());

  // --- Clone fn1's entire body (loads, compute, stores — all of it). ---
  IRMapping fn1Mapping;
  Block &fn1Entry = fn1.getBody().front();
  for (unsigned i = 0; i < fn1Entry.getNumArguments(); ++i)
    fn1Mapping.map(fn1Entry.getArgument(i), entryBlock->getArgument(i));

  // Track shared input load values: alias ID → SSA value.
  DenseMap<unsigned, Value> sharedLoadValues;

  for (auto &op : fn1Entry.without_terminator()) {
    Operation *cloned = builder.clone(op, fn1Mapping);
    // Record shared loads.
    if (auto loadOp = dyn_cast<triton::LoadOp>(&op)) {
      auto [base, _] = tracePointerBase(loadOp.getPtr());
      auto argIt = node1.baseToArgIdx.find(base);
      if (argIt != node1.baseToArgIdx.end()) {
        auto aliasIt = node1.argToAlias.find(argIt->second);
        if (aliasIt != node1.argToAlias.end() &&
            sharedAliasSet.contains(aliasIt->second)) {
          // Use the cloned result as the shared value.
          sharedLoadValues[aliasIt->second] =
              fn1Mapping.lookupOrDefault(loadOp.getResult());
        }
      }
    }
  }

  // --- Clone fn2's body, deduplicating shared input loads. ---
  IRMapping fn2Mapping;
  Block &fn2Entry = fn2.getBody().front();
  for (unsigned i = 0; i < fn2Entry.getNumArguments(); ++i) {
    unsigned fusedIdx = fn2ArgToFusedArgMap[i];
    fn2Mapping.map(fn2Entry.getArgument(i), entryBlock->getArgument(fusedIdx));
  }

  for (auto &op : fn2Entry.without_terminator()) {
    bool isSharedLoad = false;
    if (auto loadOp = dyn_cast<triton::LoadOp>(&op)) {
      auto [base, _] = tracePointerBase(loadOp.getPtr());
      auto argIt = node2.baseToArgIdx.find(base);
      if (argIt != node2.baseToArgIdx.end()) {
        auto aliasIt = node2.argToAlias.find(argIt->second);
        if (aliasIt != node2.argToAlias.end() &&
            sharedAliasSet.contains(aliasIt->second)) {
          auto sharedIt = sharedLoadValues.find(aliasIt->second);
          if (sharedIt != sharedLoadValues.end()) {
            fn2Mapping.map(loadOp.getResult(), sharedIt->second);
            isSharedLoad = true;
            LDBG("Horizontal: deduplicating load of shared alias "
                 << aliasIt->second);
          }
        }
      }
    }
    if (!isSharedLoad)
      builder.clone(op, fn2Mapping);
  }

  // Terminator: fn2's return (both functions have ReturnOp).
  Block &fn2Block = fn2.getBody().front();
  if (auto retOp = dyn_cast<triton::ReturnOp>(fn2Block.getTerminator()))
    builder.clone(*retOp, fn2Mapping);
  else
    triton::ReturnOp::create(builder, fn2.getLoc());

  return fusedFunc;
}

// The Pass — Iterative Fusion on Bipartite Graph (Algorithm 2)
class KernelFusionPass : public impl::TritonKernelFusionBase<KernelFusionPass> {
public:
  using impl::TritonKernelFusionBase<KernelFusionPass>::TritonKernelFusionBase;

  void runOnOperation() override {
    // Gate behind environment variable.
    if (!triton::tools::getBoolEnv("TRITON_ENABLE_KERNEL_FUSION")) {
      LDBG("TRITON_ENABLE_KERNEL_FUSION not set, skipping pass");
      return;
    }

    ModuleOp moduleOp = getOperation();
    LDBG("=== Kernel Fusion Pass (Bipartite DAG) ===");

    // --- Step 1: Build the bipartite data-flow graph ---
    BipartiteDAG dag = buildBipartiteDAG(moduleOp);

    if (dag.compNodes.size() < 2) {
      LDBG("Module has fewer than 2 kernels, nothing to fuse");
      return;
    }

    LDBG("Built bipartite DAG: " << dag.dataNodes.size() << " data nodes, "
                                 << dag.compNodes.size()
                                 << " computation nodes");

    // Log tensor classification.
    for (auto &[aliasId, dn] : dag.dataNodes) {
      bool hasProducer = false, hasConsumer = false;
      for (unsigned idx : dn.producerKernels)
        if (!dag.compNodes[idx].erased) {
          hasProducer = true;
          break;
        }
      for (unsigned idx : dn.consumerKernels)
        if (!dag.compNodes[idx].erased) {
          hasConsumer = true;
          break;
        }
      StringRef kind = (!hasProducer && hasConsumer)   ? "external_input"
                       : (hasProducer && hasConsumer)  ? "intermediate"
                       : (hasProducer && !hasConsumer) ? "final_output"
                                                       : "unused";
      LDBG("  Data node alias=" << aliasId << " : " << kind << " (outdegree="
                                << dag.outdegree(aliasId) << ")");
    }

    // --- Step 2: Iterative fusion (Algorithm 2) ---
    bool changed = true;
    while (changed) {
      changed = false;

      for (auto &[aliasId, dn] : dag.dataNodes) {
        // Only consider intermediate data nodes.
        if (!dag.isIntermediate(aliasId))
          continue;

        // Outdegree-1 condition: the tensor must have exactly one consumer.
        if (dag.outdegree(aliasId) != 1)
          continue;

        // Find the single non-erased producer and consumer.
        unsigned prodIdx = UINT_MAX, consIdx = UINT_MAX;
        for (unsigned idx : dn.producerKernels) {
          if (!dag.compNodes[idx].erased) {
            prodIdx = idx;
            break;
          }
        }
        for (unsigned idx : dn.consumerKernels) {
          if (!dag.compNodes[idx].erased) {
            consIdx = idx;
            break;
          }
        }
        if (prodIdx == UINT_MAX || consIdx == UINT_MAX)
          continue;
        // Cannot self-fuse.
        if (prodIdx == consIdx)
          continue;

        ComputationNode &prodNode = dag.compNodes[prodIdx];
        ComputationNode &consNode = dag.compNodes[consIdx];

        LDBG("Considering fusion through alias="
             << aliasId << ": " << prodNode.func.getName() << " + "
             << consNode.func.getName());

        //  No atomics.
        if (containsAtomics(prodNode.func)) {
          LDBG("  REJECTED: producer contains atomic ops");
          continue;
        }
        if (containsAtomics(consNode.func)) {
          LDBG("  REJECTED: consumer contains atomic ops");
          continue;
        }
        // Both must have a body.
        if (prodNode.func.isDeclaration() || consNode.func.isDeclaration()) {
          LDBG("  REJECTED: declaration (no body)");
          continue;
        }
        // Single-block body.
        if (!prodNode.func.getBody().hasOneBlock() ||
            !consNode.func.getBody().hasOneBlock()) {
          LDBG("  REJECTED: multi-block function body");
          continue;
        }
        // All accesses affine.
        bool allAffine = true;
        for (const auto &d : prodNode.descriptors)
          if (!d.isAffine()) {
            allAffine = false;
            break;
          }
        if (allAffine) {
          for (const auto &d : consNode.descriptors)
            if (!d.isAffine()) {
              allAffine = false;
              break;
            }
        }
        if (!allAffine) {
          LDBG("  REJECTED: non-affine accesses");
          continue;
        }
        // No WAW conflict.
        if (hasWAWConflict(prodNode.descriptors, consNode.descriptors,
                           prodNode.baseToArgIdx, consNode.baseToArgIdx,
                           prodNode.argToAlias, consNode.argToAlias)) {
          LDBG("  REJECTED: WAW conflict");
          continue;
        }

        // Find intermediate tensors with OneToOne or Broadcast mapping.
        auto intermediates = findIntermediateTensors(prodNode, consNode);
        if (intermediates.empty()) {
          LDBG("  REJECTED: no intermediate tensors with fusible dependency");
          continue;
        }

        LDBG("  Found " << intermediates.size()
                        << " intermediate tensor(s) to eliminate");

        // Cost model check (C8): reject if fusion is unprofitable.
        auto cost =
            estimateFusionCost(prodNode.func, consNode.func, intermediates);
        if (!cost.profitable) {
          LDBG("  REJECTED by cost model: memSaved="
               << cost.memBytesSaved << " estRegsFused=" << cost.estRegsFused
               << " estRegsUnfused=" << cost.estRegsUnfused);
          continue;
        }

        // --- Perform fusion ---
        triton::FuncOp fused =
            fuseKernels(prodNode, consNode, intermediates, moduleOp);
        if (!fused) {
          LDBG("  FAILED: fusion transform returned nullptr");
          continue;
        }

        if (!moduleOp.verify().succeeded()) {
          LDBG("  FAILED: module verification failed after fusion, undoing");
          fused.erase();
          continue;
        }

        LDBG("  SUCCESS: fused " << prodNode.func.getName() << " + "
                                 << consNode.func.getName() << " -> "
                                 << fused.getName());

        // Erase originals and update DAG.
        prodNode.func.erase();
        consNode.func.erase();
        prodNode.erased = true;
        consNode.erased = true;

        // Rebuild the DAG from the updated module to pick up the fused fn.
        dag = buildBipartiteDAG(moduleOp);
        changed = true;
        break; // Restart scan with fresh DAG.
      }
    }

    LDBG("=== Phase 1 (Vertical + Broadcast Fusion) Complete ===");

    // --- Phase 2: Horizontal fusion ---
    LDBG("=== Phase 2: Horizontal Fusion ===");
    bool hChanged = true;
    while (hChanged) {
      hChanged = false;
      auto freshDag = buildBipartiteDAG(moduleOp);
      auto hCandidates = findHorizontalCandidates(freshDag);

      for (auto &cand : hCandidates) {
        auto &cn1 = freshDag.compNodes[cand.kernel1Idx];
        auto &cn2 = freshDag.compNodes[cand.kernel2Idx];

        LDBG("Considering horizontal fusion: " << cn1.func.getName() << " + "
                                               << cn2.func.getName());

        // No atomics.
        if (containsAtomics(cn1.func) || containsAtomics(cn2.func)) {
          LDBG("  REJECTED: contains atomic ops");
          continue;
        }
        // Both must have single-block bodies.
        if (cn1.func.isDeclaration() || cn2.func.isDeclaration() ||
            !cn1.func.getBody().hasOneBlock() ||
            !cn2.func.getBody().hasOneBlock()) {
          LDBG("  REJECTED: declaration or multi-block body");
          continue;
        }

        auto fused =
            fuseHorizontal(cn1, cn2, cand.sharedInputAliases, moduleOp);
        if (!fused) {
          LDBG("  FAILED: horizontal fusion returned nullptr");
          continue;
        }

        if (!moduleOp.verify().succeeded()) {
          LDBG("  FAILED: module verification failed after horizontal fusion");
          fused.erase();
          continue;
        }

        LDBG("  SUCCESS: horizontally fused " << cn1.func.getName() << " + "
                                              << cn2.func.getName() << " -> "
                                              << fused.getName());

        cn1.func.erase();
        cn2.func.erase();
        hChanged = true;
        break; // Restart with fresh DAG.
      }
    }

    LDBG("=== Kernel Fusion Pass Complete ===");
  }
};

} // anonymous namespace
} // namespace mlir::triton
