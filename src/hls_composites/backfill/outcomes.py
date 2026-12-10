"""How the job monitor classifies this project's jobs."""

from batch_event_job_monitor.models import ExitCodeOutcomes, ExitCodeOutcomesBuilder

from hls_composites.exit_codes import NO_INPUTS

NO_INPUTS_STATE = "FAILURE_NO_INPUTS"
"""State recorded when a tile-month had no granules to composite."""

EXIT_CODE_OUTCOMES: ExitCodeOutcomes = (
    ExitCodeOutcomesBuilder().add(NO_INPUTS, NO_INPUTS_STATE, dlq=False).build()
)
"""Exit codes the monitor maps to states beyond its built-in lifecycle."""
