import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import (
    DEFAULT_ARG_SCHEMA,
    create_argument_parser,
    load_config_file,
    parse_override_arguments,
    process_parsed_args,
    merge_configs,
    ConfigNode,
    derive_config_name,
)
from src.logger import logger, setup_logging
from src.engine.active_learning import ActiveLearningEngine


ARG_SCHEMA = DEFAULT_ARG_SCHEMA


def parse_args():
    parser = create_argument_parser("Run a single AL experiment", ARG_SCHEMA)
    parsed, unknown = parser.parse_known_args()
    overrides = parse_override_arguments(unknown)
    overrides = process_parsed_args(parsed, ARG_SCHEMA, overrides)
    return parsed, overrides


def main():
    args, overrides = parse_args()
    setup_logging(getattr(args, "debug", False), getattr(args, "disable_coloring", True))

    config_path = args.config
    base_config = load_config_file(config_path)
    config = merge_configs(base_config, overrides)

    config["_config_name"] = derive_config_name(config_path)

    engine = ActiveLearningEngine(ConfigNode(config))
    engine.run()


if __name__ == "__main__":
    main()
