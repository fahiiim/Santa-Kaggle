import unittest

from benchmark_scaffold_exchange import ROOT, run_chunk
from scaffold_lazy_extract import cycles
from santa_optimality import Puzzle


class ScaffoldExchangeTests(unittest.TestCase):
    @unittest.skipUnless((ROOT/'elf_scaffold_cover.exe').is_file(), 'Build the native exchange solver')
    def test_replace_entire_fanout(self):
        p=Puzzle('toy', (3,7,11,4), (37,41), 1000)
        # The old helper 30 has two live consumers. A single rewrite cannot
        # save the bill for 10 and 30; replacing both can drop the entire cone.
        old=[['+',0,1,4],['*',0,4,5],['+',5,1,6],['+',5,2,7]]
        code, metrics=run_chunk(ROOT/'elf_scaffold_cover.exe', ['18','0','4','60','1','3'], [(p.id,p,old)])[p.id]
        self.assertEqual(len(code),3)
        self.assertGreater(metrics[1],0)

    def test_find_selected_cycles_but_not_dead_cycles(self):
        plan={10:('+',3,7),11:('+',10,1),1:('/',3,3),135:('+',120,3),120:('-',135,7)}
        self.assertFalse(cycles({3,7}, [11], plan))
        self.assertEqual(cycles({3,7},[135,11],plan), [frozenset({135,120})])


if __name__=='__main__':unittest.main()
