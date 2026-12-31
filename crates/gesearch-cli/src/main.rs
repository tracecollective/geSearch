//! `gesearch`: Primary CLI entrypoint for `geSearch` (`gestalt-search`).

fn main() -> anyhow::Result<()> {
    gestalt_search::cli::run()
}
