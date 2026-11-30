using TestItemRunner

# Rooted at this package explicitly: `@run_package_tests` resolves the root from the working
# directory and would otherwise scan sibling worktrees and silently run a different test set.
TestItemRunner.run_tests(normpath(joinpath(@__DIR__, "..")))
