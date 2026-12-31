//! `gesearchd`: Primary warm Unix-socket daemon entrypoint for `geSearch` (`gestalt-search`).

fn main() -> anyhow::Result<()> {
    gestalt_search::daemon::run_daemon_cli()
}
