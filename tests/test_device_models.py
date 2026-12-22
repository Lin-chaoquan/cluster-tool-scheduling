"""执行 python test_device_models.py，使用同目录 JSON 配置。"""
import unittest
from pathlib import Path
from simulator import Equipment

PATH = Path(__file__).resolve().parents[1] / "configs" / "device_models.json"


def move(m, head, src, dst):
    for a, n in [('PICK',src),('ROTATE',dst),('PLACE',dst)]:
        m.act(head,a,n)
        m.advance(m.tm[head].due)


def first(m):
    m.act('EFEM','LOAD','single')
    m.advance(15)
    m.switch('LL-A')
    m.advance(25)
    move(m,'TMA','LL-A','PM1')


class Tests(unittest.TestCase):
    def setUp(self):
        self.m = Equipment(PATH,batch={'a':('single',0)})

    def test_route(self):
        m = self.m
        first(m)
        self.assertEqual(m.now,45)
        m.advance(245)
        move(m,'TMA','PM1','TBS-B.IN')
        self.assertEqual(m.pm['PM1'].due,300)
        m.advance(315)
        move(m,'TMB','TBS-B.IN','PM6')
        m.advance(635)
        move(m,'TMB','PM6','TBS-A.OUT')
        m.advance(657)
        move(m,'TMA','TBS-A.OUT','LL-B')
        m.switch('LL-B')
        m.advance()
        m.act('EFEM','EXIT')
        self.assertEqual(len(m.observe()['W']),1)
        m.advance()
        self.assertEqual(m.now,690)
        self.assertEqual(m.foup.finished_count,0)
        self.assertEqual(m.efem.remaining_time(m.now),2)
        m.advance()
        self.assertEqual(m.now,692)
        self.assertEqual(m.observe()['W'],[])
        self.assertEqual(m.observe()['F']['single'],[0,0,1])
        self.assertEqual(m.observe()['G'],[1,1,692])

    def test_deadline(self):
        for delay in (25,26):
            m = Equipment(PATH)
            first(m)
            m.advance(245+delay)
            m.act('TMA','PICK','PM1')
            m.advance(250+delay-0.5)
            self.assertEqual(m.observe()['W'][0][22:25],[0,25.5-delay,1])
            m.advance()
            self.assertEqual(m.residence_log[0][2],delay-25)
            self.assertEqual(m.observe()['W'][0][23:25],[0,0])

    def test_fault(self):
        m=self.m
        first(m)
        m.advance(100)
        m.fault('PM1')
        m.advance(120)
        self.assertEqual(m.observe()['resources']['PM1'],[4,0,145])
        m.fault('PM1',False)
        m.advance(265)
        m.act('TMA','PICK','PM1')
        m.advance()
        m.advance(280)
        m.fault('PM1')
        m.advance(310)
        self.assertEqual(m.observe()['resources']['PM1'],[5,0,40])
        m.fault('PM1',False)
        m.advance(350)
        self.assertEqual(m.pm['PM1'].mode,'IDLE')

    def test_release(self):
        m=Equipment(PATH,batch={'x':('single',4)})
        self.assertEqual(m.candidates('EFEM'),[('WAIT',None)])
        m.advance()
        m.load('single')
        self.assertEqual(m.candidates('EFEM'),[])
        m.advance()
        o=m.observe()
        self.assertEqual(o['resources']['EFEM'],[2,1,3])
        self.assertEqual(len(o['resources']),18)
        self.assertEqual(len(o['W'][0]),29)
        self.assertEqual(o['F']['single'],[0,0,0])
        m.advance()
        m.switch('LL-A')
        self.assertFalse(m.efem.load_allowed)
        self.assertEqual(m.observe()['resources']['LL-A'],[0,1,10,1])

    def test_concurrent(self):
        m=Equipment(PATH)
        first(m)
        m.switch("LL-A")
        m.advance(55)
        m.load("single")
        m.advance(70)
        m.switch("LL-A")
        m.advance(80)
        move(m,"TMA","LL-A","PM2")
        m.advance(245)
        move(m,"TMA","PM1","TBS-A.IN")
        m.advance(315)
        m.act("TMA","PICK","PM2")
        m.act("TMB","PICK","TBS-A.IN")
        m.advance()
        self.assertTrue(all(r.is_holding for r in m.tm.values()))
        self.assertEqual(len(m.observe()["W"]),2)
        self.assertEqual(m.foup.wip_count,2)

    def test_mixed(self):
        m=Equipment(PATH,{'a':[10,0,0,0,0,20,0,0,0],'b':[0,2,0,0,4,0,0,0,0]},
                    {'1':('a',0),'2':('b',5)})
        m.load('a')
        m.advance(15)
        m.switch('LL-A')
        m.advance(25)
        m.act('TMA','PICK','LL-A')
        m.advance()
        self.assertNotIn(('ROTATE','PM2'),m.candidates('TMA'))
        m.act('TMA','ROTATE','PM1')
        m.advance()
        m.act('TMA','PLACE','PM1')
        m.fault('PM1')
        m.advance()
        self.assertTrue(m.tm['TMA'].is_holding)
        self.assertNotIn(('PLACE','PM1'),m.candidates('TMA'))
        self.assertEqual(m.observe()['F']['b'],[1,1,0])


if __name__=='__main__':
    unittest.main(verbosity=2)
