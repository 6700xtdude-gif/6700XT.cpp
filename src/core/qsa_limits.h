// Taylormade — QSA kernel capacity limits.
//
// These are *kernel* capacities (how much a workgroup can hold in LDS), not
// model dimensions, so they do not belong in the Invariant I1 model-constant
// audit. They must still agree between the shader and the host, otherwise the
// shader silently writes past its groupshared arrays on a long prompt.
//
// CMake defines these for both dxc and the C++ targets. The fallbacks below only
// apply to a standalone build outside CMake; if you change one, change both.

#pragma once

#include <cstdint>

#ifndef TM_QSA_MAX_SEQ
#define TM_QSA_MAX_SEQ 4096
#endif
#ifndef TM_QSA_MAX_HEAD_DIM
#define TM_QSA_MAX_HEAD_DIM 256
#endif
#ifndef TM_QSA_INDEXER_FLOATS
#define TM_QSA_INDEXER_FLOATS 512
#endif
#ifndef TM_QSA_MAX_INDEXER_HEAD_DIM
#define TM_QSA_MAX_INDEXER_HEAD_DIM 128
#endif
#ifndef TM_MOE_MAX_EXPERTS
#define TM_MOE_MAX_EXPERTS 1024
#endif

namespace tmade {

// Mode 2 (attention) keeps one score per position in LDS, so seq_len <= this.
constexpr uint32_t kN22QsaMaxSeq = TM_QSA_MAX_SEQ;
// Mode 1 (indexer) keeps one score per block, so it reaches max_seq / compress.
constexpr uint32_t kN22QsaMaxHeadDim = TM_QSA_MAX_HEAD_DIM;
constexpr uint32_t kN22QsaIndexerFloats = TM_QSA_INDEXER_FLOATS;
constexpr uint32_t kN22QsaMaxIndexerHeadDim = TM_QSA_MAX_INDEXER_HEAD_DIM;
constexpr uint32_t kN22MoeMaxExperts = TM_MOE_MAX_EXPERTS;

}  // namespace tmade
