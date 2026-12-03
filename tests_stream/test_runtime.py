import unittest

import numpy as np
from fastapi.testclient import TestClient

from neurofusion.runtime import train_bundle,predict,benchmark
from neurofusion.stream import app,handle


class RuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng=np.random.default_rng(42)
        cls.g=np.repeat(np.arange(24),4)
        cls.f=cls.g%3
        cls.y=np.tile([0,1,0,1],24)
        cls.X=rng.normal(size=(96,152))
        cls.X[:,0]+=3*cls.y
        cls.bundle=train_bundle(cls.X,cls.y,cls.g,cls.f,0,"valence",inner_folds=2,evidence="synthetic")

    def test_holdout_label_invariance(self):
        y=self.y.copy()
        y[self.f==0]=1-y[self.f==0]
        other=train_bundle(self.X,y,self.g,self.f,0,"valence",inner_folds=2,evidence="synthetic")
        self.assertEqual(self.bundle,other)

    def test_all_missing(self):
        p=predict(self.bundle,np.full((1,152),np.nan))[0]
        self.assertIsNone(p["probability"])
        self.assertFalse(p["accepted"])
        self.assertEqual(p["weights"],[0,0])

    def test_single_modality(self):
        x=self.X[:1].copy()
        x[:,:128]=np.nan
        p=predict(self.bundle,x)[0]
        self.assertEqual(p["weights"],[0,1])

    def test_benchmark(self):
        r=benchmark(self.bundle,self.X[:1],3)
        self.assertEqual(r["repeats"],3)
        self.assertGreaterEqual(r["p95_ms"],r["p50_ms"])

    def test_gaze_never_infers_affect(self):
        r=handle({"kind":"gaze","seq":0,"source":"replay","x_px":10,"y_px":20},self.bundle)
        self.assertIsNone(r["prediction"])

    def test_incompatible_trial_contract(self):
        with self.assertRaises(ValueError):
            handle({"kind":"trial_features","seq":0,"source":"replay","features":[0]*152})

    def test_websocket_replay_and_sequence(self):
        with TestClient(app) as client:
            with client.websocket_connect("/ws",headers={"origin":"http://localhost:5173"}) as ws:
                message={"kind":"eeg","seq":0,"source":"replay","samples":[1,2]}
                ws.send_json(message)
                self.assertEqual(ws.receive_json()["samples"],[1,2])
                ws.send_json(message)
                self.assertEqual(ws.receive_json()["kind"],"error")

    def test_snapshot_external_only(self):
        app.state.latest.clear()
        try:
            with TestClient(app) as client:
                with client.websocket_connect("/ws",headers={"origin":"http://localhost:5173"}) as ws:
                    ws.send_json({"kind":"eeg","seq":0,"source":"external_unverified","samples":[1,2]})
                    ws.receive_json()
                    ws.send_json({"kind":"snapshot"})
                    self.assertEqual(ws.receive_json()["events"]["eeg"]["samples"],[1,2])
                    ws.send_json({"kind":"gaze","seq":1,"source":"replay","x_px":10,"y_px":20})
                    ws.receive_json()
                    ws.send_json({"kind":"snapshot"})
                    self.assertNotIn("gaze",ws.receive_json()["events"])
        finally:
            app.state.latest.clear()

    def test_trial_no_model(self):
        r=handle({"kind":"trial_features","seq":0,"source":"replay","contract":"deap_63s_128hz_v1","features":[0]*152})
        self.assertEqual(r["status"],"model_unavailable")
        self.assertIsNone(r["prediction"])
