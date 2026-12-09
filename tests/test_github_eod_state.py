"""Remote checkpoint failure ordering and fallback selection; no live credentials."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from scripts import github_eod_state as remote
from scripts.build_fixed_screeners import write_output

NEW = 'eod-state-2026-12-07-' + 'a' * 32
BAD = 'eod-state-2026-12-02-' + 'b' * 32
GOOD = 'eod-state-2026-11-27-' + 'c' * 32
DRAFT = {'id': 42, 'tag_name': remote.TAG, 'draft': True, 'published_at': None}


def asset(name, identifier):
    return {'id': identifier, 'name': name, 'state': 'uploaded', 'size': 100, 'created_at': '2026-12-08T00:00:00Z'}


class GitHubStateTests(unittest.TestCase):
    def setUp(self):
        self.client = remote.GitHubState('owner/repo', 'dummy-test-token')
        self.client.request = Mock()
        self.client.get_release = Mock(return_value=DRAFT)
        self.client.check_release = Mock(return_value=DRAFT)

    def test_published_release_is_never_used_as_private_storage(self):
        for change in ({'draft': False}, {'published_at': '2026-12-08'}, {'tag_name': 'ordinary-release'}):
            with self.assertRaisesRegex(ValueError, 'unpublished draft'):
                remote.GitHubState.draft({**DRAFT, **change})

    def test_incomplete_upload_is_not_a_committed_generation(self):
        self.client.assets = Mock(return_value=[asset(NEW + '.tar.gz', 1), asset(BAD + '.json', 2),
                                               asset(GOOD + '.tar.gz', 3), asset(GOOD + '.json', 4)])
        commits, _ = self.client.committed(DRAFT)
        self.assertEqual([a['name'] for a in commits], [GOOD + '.json'])

    def test_corrupt_latest_restores_previous_without_changing_remote(self):
        with TemporaryDirectory() as temporary:
            destination = Path(temporary) / 'restored'
            commits = [asset(NEW + '.json', 4), asset(GOOD + '.json', 2)]
            assets = {NEW + '.tar.gz': asset(NEW + '.tar.gz', 3), GOOD + '.tar.gz': asset(GOOD + '.tar.gz', 1)}
            self.client.committed = Mock(return_value=(commits, assets))
            def download(release, item, path, limit):
                if item['name'].endswith('.json'):
                    write_output(path, {'archive': item['name'][:-5] + '.tar.gz'})
                else:
                    Path(path).write_bytes(b'archive')
            self.client.download = Mock(side_effect=download)
            def restore(archive, receipt, target):
                if receipt['archive'].startswith(NEW): raise ValueError('corrupt')
                target.mkdir(); return {'raw_session': '2026-11-27'}
            with patch.object(remote, 'restore', side_effect=restore):
                result = self.client.load(destination)
            self.assertTrue(result['used_fallback'])
            self.assertEqual(json.loads((destination / '.checkpoint-source.json').read_text())['commit'], GOOD + '.json')
            self.client.request.assert_not_called()

    def test_failed_data_upload_never_commits_or_deletes_previous(self):
        def pack(store, output):
            root = Path(output); (root / (NEW + '.tar.gz')).write_bytes(b'data')
            write_output(root / (NEW + '.json'), {})
            return {'archive': NEW + '.tar.gz'}
        self.client.upload = Mock(side_effect=ValueError('network failed'))
        with patch.object(remote, 'pack', side_effect=pack):
            with self.assertRaisesRegex(ValueError, 'network failed'):
                self.client.save('unused')
        self.assertEqual(self.client.upload.call_count, 1)
        self.client.request.assert_not_called()

    def test_verified_fallback_survives_even_when_newer_checkpoint_is_corrupt(self):
        with TemporaryDirectory() as temporary:
            store = Path(temporary); write_output(store / '.checkpoint-source.json', {'commit': GOOD + '.json'})
            def pack(store, output):
                root = Path(output); (root / (NEW + '.tar.gz')).write_bytes(b'data')
                write_output(root / (NEW + '.json'), {})
                return {'archive': NEW + '.tar.gz', 'raw_session': '2026-12-07', 'exported_session': '2026-12-07', 'size': 4}
            commits = [asset(NEW + '.json', 6), asset(BAD + '.json', 4), asset(GOOD + '.json', 2)]
            assets = {a['name']: a for a in commits}
            assets.update({name + '.tar.gz': asset(name + '.tar.gz', i) for name, i in ((NEW, 5), (BAD, 3), (GOOD, 1))})
            self.client.upload = Mock()
            self.client.committed = Mock(return_value=(commits, assets))
            with patch.object(remote, 'pack', side_effect=pack): self.client.save(store)
            self.assertTrue(str(self.client.upload.call_args_list[0].args[1]).endswith('.tar.gz'))
            self.assertTrue(str(self.client.upload.call_args_list[1].args[1]).endswith('.json'))
            self.assertEqual({call.args[1] for call in self.client.request.call_args_list}, {'/releases/assets/4', '/releases/assets/3'})
