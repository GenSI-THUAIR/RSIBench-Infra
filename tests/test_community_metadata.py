"""Offline checks for the community metadata: citation, issue forms, pull request template, policy links."""
from __future__ import annotations

from pathlib import Path
import re

import pytest
import yaml

from scripts.release.check_repo_health import checklist_commands, relative_link_targets
from scripts.release.export_source import findings

ROOT = Path(__file__).resolve().parents[1]
ISSUE_TEMPLATES = ROOT / '.github/ISSUE_TEMPLATE'
PR_TEMPLATE = ROOT / '.github/PULL_REQUEST_TEMPLATE.md'
REPO_URL = 'https://github.com/GenSI-THUAIR/RSIBench-Infra'
# Markdown files that carry the community contract and must keep their links usable.
COMMUNITY_DOCS = ('README.md', 'CONTRIBUTING.md', 'SECURITY.md', '.github/PULL_REQUEST_TEMPLATE.md')
FORM_TOP_LEVEL = {'name', 'description', 'title', 'labels', 'assignees', 'projects', 'type', 'body'}
BODY_TYPES = {'markdown', 'input', 'textarea', 'dropdown', 'checkboxes'}


def forms() -> dict[str, dict]:
    """Return the parsed GitHub issue forms, keyed by file name, excluding the chooser config."""
    return {path.name: yaml.safe_load(path.read_text())
            for path in sorted(ISSUE_TEMPLATES.glob('*.yml')) if path.name != 'config.yml'}


def task_ids() -> list[str]:
    return sorted(path.parent.name for path in (ROOT / 'tasks').glob('*/task.yaml'))


def bibtex_field(name: str) -> str:
    readme = (ROOT / 'README.md').read_text()
    match = re.search(rf'^\s*{name}\s*=\s*\{{(.+?)\}},?$', readme, re.MULTILINE)
    assert match, f'README BibTeX entry has no {name} field'
    return match.group(1).strip()


def relative_links(name: str) -> list[str]:
    """Return repository-relative link targets of one markdown file, without anchors."""
    return relative_link_targets((ROOT / name).read_text())


def test_citation_file_declares_required_cff_metadata():
    citation = yaml.safe_load((ROOT / 'CITATION.cff').read_text())
    assert citation['cff-version'] == '1.2.0'
    assert citation['type'] == 'software'
    assert citation['message'].startswith('If you use')
    assert citation['license'] == 'MIT'
    assert (ROOT / 'LICENSE').read_text().startswith('MIT License')
    assert citation['repository-code'] == REPO_URL
    assert citation['url'] == 'https://rsibench-infra.github.io/'
    assert citation['keywords'] and all(isinstance(word, str) and word for word in citation['keywords'])
    pyproject = (ROOT / 'pyproject.toml').read_text()
    assert f"version = \"{citation['version']}\"" in pyproject


def test_citation_authors_and_title_match_readme_bibtex():
    citation = yaml.safe_load((ROOT / 'CITATION.cff').read_text())
    names = []
    for author in citation['authors']:
        assert set(author) == {'given-names', 'family-names'}, author
        names.append(f"{author['given-names']} {author['family-names']}")
    assert names == [name.strip() for name in bibtex_field('author').split(' and ')]
    assert citation['title'] == bibtex_field('title').strip('{}')


def test_issue_forms_follow_github_issue_form_schema():
    parsed = forms()
    assert set(parsed) == {'bug-report.yml', 'leaderboard-submission.yml', 'new-task.yml'}
    for name, form in parsed.items():
        assert set(form) <= FORM_TOP_LEVEL, f'{name}: unsupported top-level keys'
        assert form['name'] and form['description'], name
        assert form['labels'] and all(isinstance(label, str) and label for label in form['labels']), name
        identifiers = []
        for element in form['body']:
            assert element['type'] in BODY_TYPES, f'{name}: {element["type"]}'
            attributes = element['attributes']
            assert set(element.get('validations', {})) <= {'required'}, f'{name}: {element.get("id")}'
            if element['type'] == 'markdown':
                assert attributes['value'].strip()
                assert 'id' not in element and 'validations' not in element, name
                continue
            identifiers.append(element['id'])
            assert attributes['label'].strip(), f'{name}: {element["id"]}'
            if element['type'] == 'dropdown':
                options = attributes['options']
                assert len(options) > 1 and all(isinstance(item, str) and item for item in options)
                assert len(set(options)) == len(options), f'{name}: duplicate dropdown options'
                # GitHub joins selected options with ", ", so a comma inside a label splits it.
                assert not any(',' in item for item in options), f'{name}: comma in dropdown option'
            elif element['type'] == 'checkboxes':
                assert 'validations' not in element, f'{name}: checkboxes require per-option flags'
                assert attributes['options'] and all(item['label'].strip()
                                                     for item in attributes['options'])
        assert len(identifiers) == len(set(identifiers)), f'{name}: duplicate element ids'
        assert any(element.get('validations', {}).get('required') or element['type'] == 'checkboxes'
                   for element in form['body']), f'{name}: no required field'


def test_issue_form_titles_keep_the_documented_prefixes():
    parsed = forms()
    assert parsed['bug-report.yml']['title'] == '[Bug] '
    assert parsed['new-task.yml']['title'] == '[New Task] '
    # CONTRIBUTING.md promises leaderboard issues carry this prefix; the form must prefill it.
    assert parsed['leaderboard-submission.yml']['title'] == '[Leaderboard Submission] '
    assert '[Leaderboard Submission]' in (ROOT / 'CONTRIBUTING.md').read_text()


def test_bug_report_task_dropdown_lists_every_repository_task():
    options = next(element for element in forms()['bug-report.yml']['body']
                   if element.get('id') == 'task')['attributes']['options']
    assert options[0] == 'Not task-specific'
    assert options[1:] == task_ids()
    assert len(task_ids()) == 15


def test_leaderboard_form_requires_audit_output_and_integrity_statements():
    form = forms()['leaderboard-submission.yml']
    elements = {element['id']: element for element in form['body'] if 'id' in element}
    audit = elements['audit']
    assert audit['validations']['required'] is True
    assert 'scripts/analysis/audit_sol.py' in audit['attributes']['description']
    # Lite results are priced against the published H200 denominator, not the declared H20 contract.
    assert '--hardware H200' in audit['attributes']['description']
    for field in ('model', 'agent', 'track', 'hardware', 'version', 'results', 'evidence'):
        assert elements[field]['validations']['required'] is True, field
    hardware = elements['hardware']['attributes']['options']
    assert any('H200' in option for option in hardware) and any('H20' in option for option in hardware)
    assert all(option['required'] for option in elements['checks']['attributes']['options'])
    text = (ISSUE_TEMPLATES / 'leaderboard-submission.yml').read_text()
    assert 'RSIBENCH_SMOKE=1' in text and 'submit_oci.tar.gz' in text


def test_new_task_form_requires_pinned_public_artifacts():
    form = forms()['new-task.yml']
    elements = {element['id']: element for element in form['body'] if 'id' in element}
    for field in ('task_id', 'motivation', 'model', 'engine', 'hardware', 'workload', 'gate', 'baseline'):
        assert elements[field]['validations']['required'] is True, field
    labels = ' '.join(option['label'] for option in elements['checks']['attributes']['options'])
    assert 'task.yaml' in labels and 'PROVENANCE.md' in labels
    assert 'scripts/release/build_standalone_bundle.py' in labels


def test_issue_template_config_routes_security_and_leaderboard_traffic():
    config = yaml.safe_load((ISSUE_TEMPLATES / 'config.yml').read_text())
    assert config['blank_issues_enabled'] is False
    urls = []
    for link in config['contact_links']:
        assert set(link) == {'name', 'url', 'about'}
        assert link['name'].strip() and link['about'].strip()
        assert link['url'].startswith('https://')
        urls.append(link['url'])
    assert f'{REPO_URL}/security/advisories/new' in urls
    assert 'https://rsibench-infra.github.io/' in urls


def test_pull_request_template_carries_the_local_validation_checklist():
    """The template restates the checklist, so it is held to it command for command and in order.

    A contributor reads the template rather than CONTRIBUTING.md while opening the pull request, so
    a command one side gains is a command the other side silently stops asking for. The `workflows`
    group of the health check holds the same checklist to the CI workflow.
    """
    text = PR_TEMPLATE.read_text()
    published, found = checklist_commands((ROOT / 'CONTRIBUTING.md').read_text())
    restated, present = checklist_commands(text, heading='## Local validation')
    assert found and present, 'both documents must keep the section the checklist lives under'
    assert list(restated) == list(published) and published
    for command in ('python -m schemas.build tasks/*/', 'python -m schemas.build --check tasks/*/',
                    'python -m pytest tests -q', 'python scripts/release/export_source.py',
                    'python scripts/release/check_repo_health.py'):
        assert command in published, command
    assert text.count('- [ ]') >= 8
    assert 'task.yaml' in text and 'instruction.md' in text
    assert '9e4c7f1a-3b8d-4e20-9a61-5c0f8d2b4e73' not in text, 'the canary belongs in published docs only'
    assert 'contamination canary' in text


def test_community_documents_cross_link_each_other():
    readme = (ROOT / 'README.md').read_text()
    contributing = (ROOT / 'CONTRIBUTING.md').read_text()
    security = (ROOT / 'SECURITY.md').read_text()
    for target in ('SECURITY.md', 'CITATION.cff', '.github/PULL_REQUEST_TEMPLATE.md'):
        assert f']({target})' in readme, target
    assert '](SECURITY.md)' in contributing and '](CITATION.cff)' in contributing
    assert '](CONTRIBUTING.md)' in security and '](docs/sol-audit.md)' in security
    assert f'{REPO_URL}/security/advisories/new' in security


@pytest.mark.parametrize('name', COMMUNITY_DOCS)
def test_community_document_links_and_issue_form_references_resolve(name):
    base = (ROOT / name).parent
    for target in relative_links(name):
        assert (base / target).resolve().exists(), f'{name}: broken link {target}'
    for form in re.findall(r'template=([A-Za-z0-9._-]+)', (ROOT / name).read_text()):
        assert (ISSUE_TEMPLATES / form).exists(), f'{name}: unknown issue form {form}'


@pytest.mark.parametrize('name', COMMUNITY_DOCS + ('CITATION.cff', '.github/ISSUE_TEMPLATE/config.yml',
                                                   '.github/ISSUE_TEMPLATE/bug-report.yml',
                                                   '.github/ISSUE_TEMPLATE/leaderboard-submission.yml',
                                                   '.github/ISSUE_TEMPLATE/new-task.yml'))
def test_community_files_pass_the_public_release_scan(name):
    assert findings(name, (ROOT / name).read_bytes()) == []
