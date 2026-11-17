# Model history retention and maintenance safety

## Cleanup contract

Starting the service, reaching a retention age, running a scheduled forecast or failing a request never authorizes deletion of model task history, received inputs or generated results. The legacy cleanup methods reject calls with `CleanupApprovalRequired`. This is independent of the existing forecast schedule and numerical model implementation.

1. Generate a read-only inventory with `python scripts/model_cleanup_plan.py --service-cwd <verified absolute service cwd> --output <new manifest outside runtime roots>`.
2. Review task identity, exact paths, file counts, logical byte sizes, device/inode values and SHA-256 values. The 14/30-day settings only identify proposals.
3. Obtain explicit user confirmation for the exact proposed list. The inventory tool has no delete or execute argument.
4. Arrange a separate controlled operation, revalidate paths, ownership, references, usage and the original manifest immediately before any removal, and preserve required file-content backups and audit records. Changed or unknown evidence stops the operation.

Active or unknown tasks, invalid records, orphaned results, cross-task references, symbolic links and shared hard links remain protected. Maintenance backups, acceptance evidence and incident records are excluded from ordinary cleanup. A directory listing or metadata inventory is not a restorable content backup.

## Relative paths and the maintenance gate

`runtime_paths.py` is shared by runtime settings and the read-only operator tools. Relative configuration uses the verified model process working directory, not the operator shell or workspace root. An empty setting or missing root fails closed.

The health response adds `retention_cleanup=user-confirmed-only` and `runtime_path_fingerprint`. The hash binds the service cwd, task root and icing result root without exposing paths in the public health response. `scripts/model_maintenance_probe.py` also verifies local managed identity, listener ownership, activity and the inventory, then rechecks identity. It requires the surrounding multi-repository workspace lifecycle helper; a standalone clone cannot guess process ownership in its absence. This probe does not stop, start or restart anything.

An older running process without the new safety proof is refused. Copying or committing source does not update an already running process. Deployment requires a separately authorized maintenance procedure; never bypass the refused gate or force a restart.

## Regression and CI

Run `python -B -m pytest -q -p no:cacheprovider tests` in an isolated checkout with the dependencies in `requirements-dev.txt`. A valid test-only JWT secret of at least 32 bytes is required; real environment files, credentials, model weights and task data are not test fixtures.

The tests cover startup and scheduled-call history retention, failed uploads, path resolution, activity and ownership evidence, binding and reference conflicts, legacy-call rejection, manifest-only behavior, live path proof and process identity changes. Icing regression uses synthetic numeric and raster fixtures with explicit time continuity and threshold checks; it does not claim meteorological validation. The pre-existing 73-hour real GFS sample test remains an explicitly documented opt-in requiring separately supplied input files.

`Model Safety CI` runs the entire test directory on Python 3.11 with the declared application dependencies. The Python audit guard in `.ci/sitecustomize.py` blocks writes outside the clean checkout/test scratch directories and rejects network socket connections during tests. Package installation happens before that guard in GitHub's disposable runner. Guard regressions confirm that unrelated history bytes cannot be overwritten or deleted. This is a test containment aid, not an operating-system security boundary.

No job deploys or restarts services, creates real tasks, changes DB, or deletes runtime data. GitHub uses a synthetic test JWT value, no production credentials, read-only repository permissions and pinned official checkout/setup actions. CI status is attached to each pushed commit; local test results alone are not a remote CI receipt.

## Incident and acceptance boundary

The 2026-11-17 maintenance incident combined a workspace-relative preflight error with startup retention cleanup. One icing task record and 50 result files were removed without a content backup. Historical recovery is unresolved; passing these software regressions does not restore the missing record or reverse the earlier failed preservation acceptance. Original diagnostics, maintenance backups and raw acceptance records are retained locally and are not uploaded as test data.

The initial isolated protection regression passed 68 model tests, with one pre-existing real-data opt-in unrun. Display/upload compatibility regressions passed 16/8 tests. Publication additionally runs the new CI containment regressions and validates a checkout containing only tracked source. Runtime activation remains separate from publication.
