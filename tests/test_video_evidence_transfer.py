"""Verify that the video summary mode does not transfer the MP4 back and that the metrics agree.

The default mode still resumes immutable files. The pod is `tests/verifier_pod.py`, which records
each contract separately, so a path taken on the plain download instead of the resumable one shows
up as a transfer the check did not expect.

Arguments: none. Example: PYTHONPATH=. .venv/bin/python -m unittest tests.test_video_evidence_transfer
No remote resource is created and no model is started.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

from tests.verifier_pod import VerifierPod
from verify.inference.infer_verifier import InferVerifier, _load_verifier_config


def _summary_only(root:Path,pod:VerifierPod):
    """Drive one video-only collection against *pod*, with the real evidence download wired in."""
    verifier=SimpleNamespace(environment=pod,trial_paths=SimpleNamespace(verifier_dir=root),
        logger=SimpleNamespace(info=lambda *args:None))
    async def collect(ids,**kwargs):return await InferVerifier._download_video_evidence(verifier,ids,**kwargs)
    verifier._download_video_evidence=collect
    return InferVerifier._collect_clean_benchmark(verifier,0,{'video_benchmark':{'mode':'video-only','case_ids':['case-1']}},
        SimpleNamespace(gate_kind='video-reference',collect_video_outputs=False))


class VideoEvidenceTransferTest(unittest.IsolatedAsyncioTestCase):
    async def test_summary_only_never_downloads_mp4_and_preserves_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            cases=[{'id':'case-1','file':'video-outputs/case-1.mp4','sha256':'a'*64,'passed':True}]
            gate={'accuracy':1.0,'passed':True,'cases':cases}
            summary={'gate':gate,'performance':{'output_throughput':6.63,'wall_time_sec':2171.9}}
            pod=VerifierPod()
            pod.publish_benchmark(summary)
            pod.publish('video-evidence.json',{'cases':cases})
            result=await _summary_only(root,pod)
            self.assertEqual(result,summary)
            fetched=pod.downloads+pod.completed_downloads
            self.assertFalse([path for path in fetched if path.endswith('.mp4')])
            self.assertFalse((root/'video-outputs').exists())
            self.assertFalse(json.loads((root/'video-collection.json').read_text())['media_collected'])

    async def test_summary_only_rejects_inconsistent_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            evidence=[{'id':'case-1','file':'video-outputs/case-1.mp4','sha256':'a'*64}]
            # Both published copies of the gate agree; only the per-case evidence disagrees.
            gate={'accuracy':1.0,'passed':True,'cases':[{**evidence[0],'sha256':'b'*64}]}
            pod=VerifierPod()
            pod.publish_benchmark({'gate':gate})
            pod.publish('video-evidence.json',{'cases':evidence})
            with self.assertRaisesRegex(ValueError,'video gate / evidence mismatch'):
                await _summary_only(root,pod)

    def test_wan_compiled_transport_policy_does_not_change_video_protocol(self):
        root=Path(__file__).resolve().parents[1]
        tests=root/'tasks/infer-wan2p2ti2v-5b/tests'
        self.assertFalse(_load_verifier_config(tests).collect_video_outputs)
        raw=json.loads((tests/'verifier-config.json').read_text())
        self.assertNotIn('collect_video_outputs',raw['video_benchmark'])
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            raw['collect_video_outputs']='false'
            (folder/'verifier-config.json').write_text(json.dumps(raw))
            with self.assertRaisesRegex(TypeError,'boolean'):_load_verifier_config(folder)

    async def test_video_files_use_completed_download_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = b"video-evidence"
            manifest = {
                "cases": [{
                    "id": "case-1",
                    "file": "video-outputs/case-1.mp4",
                    "sha256": hashlib.sha256(video).hexdigest(),
                }]
            }
            pod = VerifierPod()
            pod.publish("video-evidence.json", manifest)
            pod.publish("video-outputs/case-1.mp4", video)
            verifier = SimpleNamespace(
                environment=pod,
                trial_paths=SimpleNamespace(verifier_dir=root),
            )

            await InferVerifier._download_video_evidence(verifier, ["case-1"])

            # Media is immutable once the driver finished it, so it travels on the resumable
            # contract and never on the plain download.
            self.assertEqual(pod.completed_downloads, [
                "/logs/verifier/video-evidence.json",
                "/logs/verifier/video-outputs/case-1.mp4",
            ])
            self.assertEqual(pod.downloads, [])
            self.assertEqual(
                (root / "video-outputs/case-1.mp4").read_bytes(), video
            )
