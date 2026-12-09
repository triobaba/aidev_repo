"""Tests for the regular-expression rules in analysis.py.

The rules are the study's measuring instrument, so these examples pin down what each one
does and does not match. Run with `pytest` or `python3 tests/test_rules.py` from the package root.

The KNOWN_FALSE_POSITIVES section records strings the rules match although they are not
evidence. They are asserted as matches on purpose: the paper's numbers were produced with
these rules, so a change in any of them should be a visible, deliberate decision.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # analysis.py is at the root
import analysis as a  # noqa: E402


def text_hits(text):
    return {k for k, p in a.EVID_PATTERNS.items() if p.search(text)}


def test_perf_title_matches():
    for title in ["Optimize query planner", "perf: cache compiled regexes", "Speed up the build",
                  "Make parsing 2x faster", "Reduce p99 latency", "Improve efficiency of the scheduler",
                  "Memoize selector results", "Fix slowdown in startup"]:
        assert a.PERF_TITLE.search(title), title


def test_perf_title_non_matches():
    for title in ["Fix typo in README", "Refactor profile page", "Add performant-ui dependency",
                  "Update dependencies", "Add dark mode"]:
        assert not a.PERF_TITLE.search(title), title


def test_bench_profile_vocab():
    for text in ["Ran the benchmarks before and after", "Profiling shows the hot loop is in parse()",
                 "Measured with hyperfine", "see the flame graph", "cProfile output attached"]:
        assert "bench_profile_vocab" in text_hits(text), text
    for text in ["Update the user profile page", "Add a workbench panel", "Cleaner code"]:
        assert "bench_profile_vocab" not in text_hits(text), text


def test_x_speedup():
    for text in ["2.5x faster on large inputs", "a 3× speedup", "roughly ~10x"]:
        assert "x_speedup" in text_hits(text), text
    for text in ["render at 1920x1080", "mask with 0x1F", "runs on x86", "version 2 of the API"]:
        assert "x_speedup" not in text_hits(text), text


def test_pct_change():
    for text in ["40% faster cold start", "reduced memory usage by 30%", "improves throughput by ~12.5%",
                 "a 15% reduction in allocations"]:
        assert "pct_change" in text_hits(text), text
    for text in ["100% test coverage", "used by 50% of users", "set opacity to 80%"]:
        assert "pct_change" not in text_hits(text), text


def test_from_to_measure():
    for text in ["3.2s -> 1.1s", "went from 120 ms to 40 ms", "500MB → 200MB", "2.1 s vs 0.9 s"]:
        assert "from_to_measure" in text_hits(text), text
    for text in ["migrate from v1 to v2", "accepts 5 to 10 items", "retry limit 5 -> 10"]:
        assert "from_to_measure" not in text_hits(text), text


def test_before_after_labels():
    for text in ["Before: 120ms\nAfter: 40ms", "| Before | After |\n|---|---|\n| 3.2s | 1.1s |",
                 "**Before**: 900 MB\n**After**: 400 MB"]:
        assert "before_after_labels" in text_hits(text), text
    for text in ["Run the migration before merging", "Compared before and after the change"]:
        assert "before_after_labels" not in text_hits(text), text


def test_text_evidence_combines_rules():
    found, hits = a.text_evidence("Speed up parser", "Benchmarks: 3.2s -> 1.1s (2.9x faster)")
    assert found
    assert {k for k, v in hits.items() if v} == {"bench_profile_vocab", "x_speedup", "from_to_measure"}
    assert a.text_evidence("Tidy imports", None) == (False, {k: False for k in a.EVID_PATTERNS})


def test_test_file_name_rule():
    for path in ["tests/test_parser.py", "pkg/parser_test.go", "src/app.test.ts", "src/app.spec.tsx",
                 "src/test/java/FooTest.java", "spec/models/user_spec.rb", "conftest.py", "ParserTests.cs"]:
        assert a.TEST_NAME.search(path), path
    for path in ["src/parser.py", "tests/golden/expected_output.txt", "docs/testing.md",
                 "src/contest.py", "src/protest_handler.go"]:
        assert not a.TEST_NAME.search(path), path


def test_test_directory_rule():
    for path in ["tests/golden/expected_output.txt", "src/__tests__/app.js", "e2e/login.ts", "test/data.json"]:
        assert a.TEST_DIR.search(path), path
    for path in ["src/contest/entry.py", "src/latest/index.ts", "docs/testing.md"]:
        assert not a.TEST_DIR.search(path), path


def test_benchmark_file_rule():
    for path in ["benches/parse.rs", "benchmarks/run.py", "perf/load_test.js", "src/parser_bench.go",
                 "BENCHMARK.md"]:
        assert a.BENCH_PATH.search(path), path
    for path in ["src/parser.py", "docs/performance.md", "src/perfect.ts"]:
        assert not a.BENCH_PATH.search(path), path


KNOWN_FALSE_POSITIVES = {
    "bench_profile_vocab": ["Meets the acceptance criterion in the ticket"],   # "criterion" is also a Rust tool
    "x_speedup": ["Retry the request 3x on failure"],                          # a count, not a speed-up
    "pct_change": ["Improve test coverage to 90%"],                            # not a performance change
    "from_to_measure": ["Increase the timeout from 5s to 10s"],                # a setting, not a measurement
    "before_after_labels": ["Before:\n```js\nfoo()\n```\nAfter:\n```js\nbar()\n```"],  # code, not numbers
}
KNOWN_FALSE_POSITIVE_PATHS = {
    "TEST_NAME": ["src/Audit.java", "src/Latest.cs"],   # case-insensitive "IT." / "Test." suffix
    "BENCH_PATH": ["src/workbench.tsx"],                # any file name containing "bench"
}


def test_known_false_positives_still_match():
    for rule, texts in KNOWN_FALSE_POSITIVES.items():
        for text in texts:
            assert rule in text_hits(text), (rule, text)
    for rule, paths in KNOWN_FALSE_POSITIVE_PATHS.items():
        for path in paths:
            assert getattr(a, rule).search(path), (rule, path)


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_") and callable(f)]
    for f in tests:
        f()
        print("ok  ", f.__name__)
    print(f"{len(tests)} tests passed")
