"""The collection scan is held against a synthetic step carrying every shape it has to read.

`tests/collection_artifacts.py` reads what a verifier downloads out of the route's own source, and
the fixtures that stand in for a scored run are measured against it: a shape the scan misreads
quietly shrinks or inflates what those fixtures must publish. The real route carries one example
of each shape at a time, so the rules are held here against a step written for the purpose - the
guarded and unguarded tiers, a branch per gate kind, a helper reached through a branch, a download
contract resolved into a local, and a remote path built at runtime.

That step is never executed; only its source is parsed. The route itself is held against a driven
run in `tests/test_verifier_pod.py`, which is where a collection can be driven against a pod.

Arguments: none. Example: PYTHONPATH=. .venv/bin/python -m pytest tests/test_collection_artifacts.py
No remote resource is created and no model is started.
"""
from __future__ import annotations

from tests.collection_artifacts import (fetches, gate_kinds, optional_artifacts,
                                        optional_list_is_collected_under_a_guard,
                                        required_artifacts)


class Route:
    """A collection step written to carry every shape the scan reads, parsed and never run."""

    async def _collect_clean_benchmark(self, config):
        await self.environment.download_file('/logs/verifier/gate-result.json', 'gate-result.json')
        optional_names = ['performance.log']
        if config.gate_kind == 'video-reference':
            if config.mode == 'video-only':
                await self._fetch_manifest()
            else:
                optional_names.append('single-output.mp4')
        if config.gate_kind == 'tts-c1-wer':
            optional_names.extend(['speech-measurements.json', 'speech-wer.jsonl'])
            await self._fetch_manifest()
        for name in optional_names:
            try:
                await self.environment.download_file(f'/logs/verifier/{name}', name)
            except Exception:
                self.logger.info('Optional benchmark artifact missing: %s', name)
        try:
            await self.environment.download_file('/logs/verifier/notes.txt', 'notes.txt')
        except Exception:
            self.logger.info('Optional benchmark artifact missing: notes.txt')
        await self.environment.download_file('/logs/verifier/benchmark-summary.json', 'summary')

    async def _fetch_manifest(self):
        download = getattr(self.environment, 'download_completed_file',
                           self.environment.download_file)
        await download('/logs/verifier/manifest.json', 'manifest.json')
        for case in self.cases:
            await download(f'/logs/verifier/media/{case}.mp4', case)


class UnguardedRoute:
    """A step whose optional list is collected without a guard, so its names are not optional."""

    async def _collect_clean_benchmark(self, config):
        optional_names = ['performance.log']
        for name in optional_names:
            await self.environment.download_file(f'/logs/verifier/{name}', name)


def test_a_fetch_outside_every_guard_is_required_and_a_guarded_one_is_optional():
    # The two documents fetched outside any `try` are what a passing run records; `notes.txt` is
    # fetched inside one, so its absence is logged and a fixture need not publish it.
    assert required_artifacts(owner=Route) == {'gate-result.json', 'benchmark-summary.json'}
    assert 'notes.txt' in optional_artifacts(owner=Route)


def test_the_names_of_a_guarded_list_are_read_from_the_list_and_not_from_its_loop():
    # Each remote path in that loop is built from the loop variable, so the names come from the
    # list - its literal elements, and whatever a branch appends or extends it with, in order.
    assert optional_artifacts(owner=Route) == ['performance.log', 'notes.txt']
    assert optional_artifacts('tts-c1-wer', owner=Route) == [
        'performance.log', 'speech-measurements.json', 'speech-wer.jsonl', 'notes.txt']


def test_an_artifact_a_gate_kind_branch_selects_belongs_to_that_kind_alone():
    assert gate_kinds(owner=Route) == ('video-reference', 'tts-c1-wer')
    # A kind's artifact joins the set of that kind and of no other, while what every run fetches
    # stays in both. A branch nested inside a gate-kind test keeps the kind that reached it, so the
    # single file of a video task that collects no manifest is still a video artifact.
    assert optional_artifacts('video-reference', owner=Route) == [
        'performance.log', 'single-output.mp4', 'notes.txt']
    assert 'single-output.mp4' not in optional_artifacts('tts-c1-wer', owner=Route)


def test_a_helper_is_followed_under_every_branch_that_reaches_it():
    # The manifest is fetched by a helper the step awaits on `self`, and both branches that reach
    # it record it: a required fetch moved behind such a helper is what a scan of the step's own
    # calls would lose, and a helper shared by two kinds belongs to each of them.
    assert 'manifest.json' in required_artifacts('video-reference', owner=Route)
    assert 'manifest.json' in required_artifacts('tts-c1-wer', owner=Route)
    # It is required, not optional: the helper is awaited outside every guard.
    assert 'manifest.json' not in optional_artifacts('video-reference', owner=Route)
    # And it belongs to the kinds that reach it rather than to every run.
    assert 'manifest.json' not in required_artifacts(owner=Route)


def test_a_download_contract_resolved_into_a_local_is_still_a_download():
    # The helper picks its contract with `getattr`, falling back to the plain one, so the call that
    # fetches the manifest names neither the environment nor a transport method.
    source = {fetch.name for fetch in fetches(owner=Route, entry='_fetch_manifest')}
    assert source == {'manifest.json'}


def test_a_remote_path_built_at_runtime_is_not_read_as_an_artifact():
    # One file per case travels under a path built from the case ID. Reading it here would mean
    # inventing a name, so the scan states the limit instead, and the transfer is priced and driven
    # in `tests/test_clean_artifact_budget.py`.
    assert not [fetch for fetch in fetches(owner=Route) if fetch.name.endswith('.mp4')
                and fetch.name != 'single-output.mp4']


def test_an_optional_list_is_only_read_as_optional_when_its_loop_is_guarded():
    assert optional_list_is_collected_under_a_guard(owner=Route)
    # A list collected without a guard holds artifacts whose absence voids a run, so calling them
    # optional would shrink what every fixture has to publish.
    assert not optional_list_is_collected_under_a_guard(owner=UnguardedRoute)
    # The route the fixtures are measured against collects its list under a guard, which is what
    # lets the names there be read as the optional tier.
    assert optional_list_is_collected_under_a_guard()


def test_a_gate_kind_of_the_production_route_records_more_than_every_run_does():
    every = required_artifacts()
    assert every, 'the collection step fetches no fixed artifact; the scan is stale'
    kinds = gate_kinds()
    assert kinds, 'no gate kind collects an artifact of its own; the scan is stale'
    # Every kind records what any run records, and at least one records more. Without that second
    # relation the gate-kind dimension would be dead weight, and a plain reading of the route -
    # which is what the fixtures were measured against before - would miss nothing.
    assert all(every <= required_artifacts(kind) for kind in kinds)
    assert any(every < required_artifacts(kind) for kind in kinds)
