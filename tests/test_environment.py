"""赛题各类配方的单片路径验证，不生成训练数据或定义基准策略。"""
import unittest
from environment import ClusterToolEnv
from run_simulation import verify_path


class InterfaceTests(unittest.TestCase):
    def test_recipes(self):
        cases = {
            "single": [[200]*4+[300]*5],
            "mix1": [[200]*4+[300]*3+[0]*2,[200]*4+[0]*3+[150]*2],
            "mix2": [[180]*2+[0]*2+[300]*3+[0]*2,[0]*2+[170]*2+[0]*3+[150]*2],
            "mix3": [[50]*2+[0]*2+[100]*5,[0]*2+[150]*2+[130]*5],
        }
        for name, rows in cases.items():
            recipes = {str(i):row for i,row in enumerate(rows)}
            for k,v in recipes.items():
                with self.subTest(scene=name, recipe=k):
                    i = next(j for j in range(4) if v[j])
                    b = next(j for j in range(4,9) if v[j])
                    env = ClusterToolEnv(recipes=recipes,batch={"W":(k,0)})
                    result = verify_path(env,k,f"PM{i+1}",f"PM{b+1}")
                    self.assertEqual(result["makespan_s"],192+v[i]+v[b])
                    self.assertEqual(result["wlc_count"],0)

    def test_fault_replay(self):
        e = ClusterToolEnv(batch={"W":("single",0)},faults=[("PM2",100,125)])
        def trial():
            e.reset(seed=42)
            self.assertEqual(verify_path(e,"single","PM2","PM6")["makespan_s"],717)
            return e.get_logs()
        self.assertEqual(trial(),trial())

    def test_invalid(self):
        e = ClusterToolEnv()
        before = e.observe()
        with self.assertRaises(ValueError):
            e.step({"EFEM":("LOAD","single"),"TMA":("PICK","PM1")})
        self.assertEqual(before,e.observe())
        self.assertIsNone(e.get_metrics()["makespan_s"])

    def test_manual(self):
        e = ClusterToolEnv()
        e.set_fault("PM1")
        self.assertEqual(e.observe()["resources"]["PM1"][1],0)
        e.set_fault("PM1",False)
        self.assertEqual(e.observe()["resources"]["PM1"][1],1)
