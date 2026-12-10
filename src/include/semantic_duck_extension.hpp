#pragma once

// DuckDB's generated static-extension loader derives the header and class name
// from the extension name (semantic_duck -> semantic_duck_extension.hpp,
// SemanticDuckExtension). The implementation lives in skein_extension.hpp.
#include "skein_extension.hpp"

namespace duckdb {

using SemanticDuckExtension = SkeinExtension;

}// namespace duckdb
