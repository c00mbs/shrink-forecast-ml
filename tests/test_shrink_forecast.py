import pathlib, sys, unittest
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/"src"))
from shrink_forecast_ml.tree import RegressionTree
from shrink_forecast_ml.boosting import GradientBoostingRegressor
from shrink_forecast_ml.linear import RidgeRegression
from shrink_forecast_ml.conformal import SplitConformalRegressor, interval_coverage
from shrink_forecast_ml.data import generate_dataset, FEATURES
from shrink_forecast_ml.drift import psi, psi_report
from shrink_forecast_ml.metrics import mae, rmse, r2, kfold_indices
from shrink_forecast_ml.config import validate_config

class TestTree(unittest.TestCase):
    def test_step_function(self):
        X=[[float(i)] for i in range(100)]; y=[0.0]*50+[10.0]*50
        t=RegressionTree(max_depth=2,min_samples_leaf=5).fit(X,y)
        self.assertLess(t.predict_one([10.0]),1.0)
        self.assertGreater(t.predict_one([90.0]),9.0)
    def test_constant_target_is_leaf(self):
        t=RegressionTree().fit([[1.0],[2.0]]*20,[3.0]*40)
        self.assertEqual(t.predict_one([99.0]),3.0)
    def test_rejects_ragged(self):
        with self.assertRaises(ValueError): RegressionTree().fit([[1.0],[1.0,2.0]],[1.0,2.0])

class TestBoostingAndBaselines(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X,cls.y,cls.names=generate_dataset(n=800,seed=1)
        cls.Xtr,cls.ytr=cls.X[:600],cls.y[:600]
        cls.Xte,cls.yte=cls.X[600:],cls.y[600:]
    def test_beats_mean_baseline(self):
        m=GradientBoostingRegressor(n_estimators=150,random_state=3).fit(self.Xtr,self.ytr)
        mean_pred=[sum(self.ytr)/len(self.ytr)]*len(self.yte)
        self.assertLess(mae(self.yte,m.predict(self.Xte)),mae(self.yte,mean_pred))
    def test_deterministic_given_seed(self):
        a=GradientBoostingRegressor(n_estimators=40,random_state=5).fit(self.Xtr,self.ytr)
        b=GradientBoostingRegressor(n_estimators=40,random_state=5).fit(self.Xtr,self.ytr)
        self.assertEqual(a.predict(self.Xte),b.predict(self.Xte))
    def test_importances_sum_to_one(self):
        m=GradientBoostingRegressor(n_estimators=40,random_state=5).fit(self.Xtr,self.ytr)
        self.assertAlmostEqual(sum(m.feature_importances_),1.0,places=6)
        self.assertEqual(len(m.feature_importances_),len(FEATURES))
    def test_ridge_recovers_linear(self):
        X=[[float(i),float(i%7)] for i in range(200)]
        y=[2.0*r[0]-3.0*r[1]+5.0 for r in X]
        r=RidgeRegression(alpha=1e-6).fit(X,y)
        self.assertLess(mae(y,r.predict(X)),0.05)

class TestConformal(unittest.TestCase):
    def test_coverage_near_nominal(self):
        X,y,_=generate_dataset(n=1200,seed=9)
        conf=SplitConformalRegressor(
            GradientBoostingRegressor(n_estimators=120,random_state=2),alpha=0.10)
        conf.fit(X[:700],y[:700],X[700:950],y[700:950])
        cov=interval_coverage(y[950:],conf.predict_interval(X[950:]))
        self.assertGreater(cov,0.80); self.assertLessEqual(cov,1.0)
    def test_interval_brackets_point(self):
        X,y,_=generate_dataset(n=400,seed=4)
        conf=SplitConformalRegressor(GradientBoostingRegressor(n_estimators=30),alpha=0.2)
        conf.fit(X[:200],y[:200],X[200:300],y[200:300])
        for p,(lo,hi) in zip(conf.predict(X[300:]),conf.predict_interval(X[300:])):
            self.assertLessEqual(lo,p); self.assertGreaterEqual(hi,p)

class TestDataDriftMetricsConfig(unittest.TestCase):
    def test_dataset_deterministic_and_shaped(self):
        X1,y1,n1=generate_dataset(n=100,seed=42); X2,y2,_=generate_dataset(n=100,seed=42)
        self.assertEqual(X1,X2); self.assertEqual(y1,y2); self.assertEqual(n1,FEATURES)
        self.assertTrue(all(0.15<=v<=8.0 for v in y1))
    def test_psi_identical_near_zero_shifted_large(self):
        ref=[float(i%50) for i in range(1000)]
        self.assertLess(psi(ref,ref[:]),0.01)
        self.assertGreater(psi(ref,[v+40 for v in ref]),0.25)
    def test_metrics_known_values(self):
        self.assertAlmostEqual(mae([1,2],[1,4]),1.0)
        self.assertAlmostEqual(rmse([1,2],[1,4]),2**0.5)
        self.assertAlmostEqual(r2([1,2,3],[1,2,3]),1.0)
    def test_kfold_partitions(self):
        seen=[]
        for tr,va in kfold_indices(50,k=5,seed=0):
            self.assertEqual(sorted(tr+va),list(range(50))); seen+=va
        self.assertEqual(sorted(seen),list(range(50)))
    def test_config_validation(self):
        self.assertEqual(validate_config({"max_depth":4}).max_depth,4)
        with self.assertRaises(ValueError): validate_config({"nope":1})
        with self.assertRaises(ValueError): validate_config({"learning_rate":5})
        with self.assertRaises(ValueError): validate_config({"seed":"x"})
if __name__=="__main__": unittest.main()
