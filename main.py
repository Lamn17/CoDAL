import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config import (
    DEFAULT_ARG_SCHEMA,
    create_argument_parser,
    load_config_file,
    parse_override_arguments,
    merge_configs,
    ConfigNode,
)
from src.logger import logger, setup_logging
from src.engine.active_learning import ActiveLearningEngine


def main():
    parser = create_argument_parser("NOVA-MIX: Active Learning for VLMs", DEFAULT_ARG_SCHEMA)
    args, unknown = parser.parse_known_args()
    overrides = parse_override_arguments(unknown)

    setup_logging(getattr(args, "debug", False), getattr(args, "disable_coloring", True))

    config_path = args.config
    base_config = load_config_file(config_path)
    config = merge_configs(base_config, overrides)

    config_name = os.path.splitext(os.path.basename(config_path))[0]
    config["_config_name"] = config_name

    engine = ActiveLearningEngine(ConfigNode(config))
    engine.run()


if __name__ == "__main__":
    main()
