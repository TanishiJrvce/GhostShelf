import sys
import tempfile
import unittest
import subprocess
import csv
import json
import os
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import phase3_data as data
from phase3_fixture import fixture
from phase2_runtime import peak_mb


class Phase3DataFixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory(dir=data.ROOT/'results');cls.folder=Path(cls.tmp.name)
        cls.patch=patch.object(data,'OUT',cls.folder);cls.patch.start()
        cls.db=data.connect();fixture(cls.db)
        data.save(cls.db,'buyer_clusters.csv','SELECT market,count(*) AS clusters,count(*) FILTER(WHERE NOT buyer_observed) AS order_scoped_unknown_clusters FROM buyer_codes GROUP BY 1')
        data.build(cls.db)

    @classmethod
    def tearDownClass(cls):
        cls.db.close();cls.patch.stop();cls.tmp.cleanup()
        print('Phase 3 preparation CPU fixture peak MB:',peak_mb(),flush=True)

    def test_all_estimator_inputs_exist(self):
        for name in ('histograms.csv','avoidance_counts.csv','usage_iowa.csv','usage_online_retail_ii.csv',
            'gap_iowa.csv','switch_observations.csv','season_iowa.csv','post_iowa.csv','event_candidates.csv'):
            self.assertTrue((self.folder/name).exists(),name)

    def test_real_quotes_and_earlier_usage(self):
        self.assertEqual(self.db.execute("SELECT count(*) FROM price_months WHERE market='iowa' AND month<DATE '2025-07-01'").fetchone()[0],0)
        self.assertGreater(self.db.execute("SELECT count(*) FROM usage_iowa WHERE period=2025 AND z IS NOT NULL").fetchone()[0],0)

    def test_fake_events_are_held_out_from_their_control_pool(self):
        self.assertEqual(self.db.execute("SELECT count(*) FROM event_candidates WHERE kind='fake_date' AND hash(product,17031)%2=1").fetchone()[0],0)

    def test_boundary_lines_have_explicit_counts(self):
        self.assertTrue((self.folder/'histogram_boundary_counts.csv').exists())
        self.assertGreater(self.db.execute('SELECT sum(n) FROM histograms').fetchone()[0],0)

    def test_full_estimation_path_recovers_the_known_temporary_cut(self):
        interpreter='C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1207-868-0_26.1207.868.0_x64__3k8sg7r9htsxt/dependencies/python/python.exe'
        env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
        run=subprocess.run([interpreter,str(data.ROOT/'scripts/phase3_estimate.py'),str(self.folder),'--bootstrap-reps','39'],
            stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',env=env)
        self.assertEqual(run.returncode,0,run.stdout)
        with (self.folder/'temporary_cut_responses.csv').open(encoding='utf-8',newline='') as stream:rows=list(csv.DictReader(stream))
        spike=next(r for r in rows if r['market']=='iowa' and r['offset']=='0')
        self.assertAlmostEqual(float(spike['estimate']),1,places=6)
        self.assertTrue((self.folder/'placebo_gate.json').exists())


if __name__=='__main__':unittest.main()
