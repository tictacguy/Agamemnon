#include "aga/moe_backend.hpp"

namespace aga {

static MoeExpertsFn g_moe_backend = nullptr;

void register_moe_backend(MoeExpertsFn fn) { g_moe_backend = fn; }
MoeExpertsFn moe_backend() { return g_moe_backend; }

}  // namespace aga
