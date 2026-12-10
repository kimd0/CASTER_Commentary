"""Generate and score commentary from prepared segment JSONL files."""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Experiment YAML under configs/.")
    parser.add_argument("--experiment", help="Run one named experiment from the YAML.")
    args = parser.parse_args()

    from caster_commentary.experiments.run_output import setup_logging
    from caster_commentary.experiments.run_suite import run_suite

    setup_logging("INFO")
    run_suite(args.config, args.experiment)


if __name__ == "__main__":
    main()
