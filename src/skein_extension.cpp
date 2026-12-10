#define DUCKDB_EXTENSION_MAIN

#include "skein_extension.hpp"

#include "duckdb/parser/parser.hpp"
#include "duckdb/parser/statement/extension_statement.hpp"
#include "duckdb/optimizer/optimizer_extension.hpp"
#include "flock/core/common.hpp"
#include "flock/core/config.hpp"
#include "flock/custom_parser/query_parser.hpp"
#include "flock/functions/operator/optimizer_rewrite.hpp"
#include "flock/runtime/semantic_settings.h"

#include <flock/model_manager/model.hpp>

namespace duckdb {

static void LoadInternal(ExtensionLoader& loader) {
    flock::Config::Configure(loader);

    // Register parser and binder hooks using extension registration APIs.
    auto& config = DBConfig::GetConfig(loader.GetDatabaseInstance());
    flock::RegisterSemanticSettings(config);

    // Plan rewrite (llm_filter WHERE predicates -> LogicalSemFilter). Runs after
    // DuckDB's optimizers; gated on the semantic_rewrite_enabled setting.
    OptimizerExtension semantic_rewrite;
    semantic_rewrite.optimize_function = flock::SemanticOptimizeFunction;
    OptimizerExtension::Register(config, semantic_rewrite);

    DuckParserExtension duck_parser;
    ParserExtension::Register(config, duck_parser);
    OperatorExtension::Register(config, make_shared_ptr<DuckOperatorExtension>());
}

ParserExtensionParseResult duck_parse(ParserExtensionInfo*, const std::string& query) {
    flock::QueryParser query_parser;

    // Translate and print SQL queries for each input query
    std::string sql_query = query_parser.ParseQuery(query);

    // Parse and return the statement using DuckDB's parser
    Parser parser;
    parser.ParseQuery(sql_query);
    auto statements = std::move(parser.statements);

    return ParserExtensionParseResult(
            make_uniq_base<ParserExtensionParseData, DuckParseData>(std::move(statements[0])));
}

ParserExtensionPlanResult duck_plan(ParserExtensionInfo*, ClientContext& context,
                                    unique_ptr<ParserExtensionParseData> parse_data) {
    if (auto state = context.registered_state->Get<DuckState>("duck")) {
        context.registered_state->Remove("duck");
    }
    context.registered_state->GetOrCreate<DuckState>("duck", std::move(parse_data));
    throw BinderException("Use duck_bind instead");
}

BoundStatement duck_bind(ClientContext& context, Binder& binder, OperatorExtensionInfo* info, SQLStatement& statement) {
    switch (statement.type) {
        case StatementType::EXTENSION_STATEMENT: {
            auto& extension_statement = dynamic_cast<ExtensionStatement&>(statement);
            if (extension_statement.extension.parse_function == duck_parse) {
                if (const auto duck_state = context.registered_state->Get<DuckState>("duck")) {
                    const auto duck_binder = Binder::CreateBinder(context, &binder);
                    const auto duck_parse_data = dynamic_cast<DuckParseData*>(duck_state->parse_data.get());
                    auto bound_statement = duck_binder->Bind(*(duck_parse_data->statement));
                    BoundStatement result;
                    return bound_statement;
                }
                throw BinderException("Registered state not found");
            }
        }
        default:
            // No-op empty
            return {};
    }
}

void SkeinExtension::Load(ExtensionLoader& loader) { LoadInternal(loader); }

std::string SkeinExtension::Name() { return "semantic_duck"; }
std::string SkeinExtension::Version() const { return "v0.3.0"; }

}// namespace duckdb

extern "C" {

DUCKDB_CPP_EXTENSION_ENTRY(semantic_duck, loader) {
    duckdb::LoadInternal(loader);
}
}
