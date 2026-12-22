// PacParse for a sparse encode: every block says how many bit planes it has (its events'
// offsets and values, or a dense block's elements), instead of one element size per call.
#define SBZ_PLANES_PER_BLOCK 1
#include "PacParse.slang"
