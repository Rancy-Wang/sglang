"""CPU contracts: budget isolation, full final validation and bounded lookahead."""
import time
from types import SimpleNamespace
import unittest

from ouro_budget import budget, validate_export_metadata
from producer_pool import FeaturePrefetch
from assess_convergence import assess


class BudgetTests(unittest.TestCase):
    def test_only_authorized_budgets(self):
        for kind,world,batch,topology,samples in [('raven',8,1,'colocated',80000),
                ('huginn',3,2,'disaggregated',60000),('inkling',3,2,'disaggregated',60000)]:
            with self.subTest(kind=kind):
                result=budget(world,batch,1,10000,topology,kind)
                self.assertEqual(result['planned_consumed_samples'],samples)
                self.assertEqual(result['warmup_steps'],400)
        for args in [(8,1,4,10000,'colocated','raven'),(8,1,1,251046,'colocated','raven'),
                     (8,1,1,10000,'colocated','inkling'),(3,1,1,10000,'disaggregated','huginn')]:
            with self.subTest(args=args),self.assertRaises(ValueError):budget(*args)

    def test_export_rejects_old_schedule_and_incomplete_validation(self):
        meta={**budget(3,2,1,10000,'disaggregated','inkling'),'complete':True,'mode':'full',
              'global_step':10000,'total_steps':10000,'consumed_samples':60000,'epoch':0}
        validation={'scope':'full','global_step':10000,'examples':1330}
        data={'counts':{'val':1330}}
        validate_export_metadata(meta,data,validation)
        for mutation in [{'consumed_samples':59999},{'global_step':9999},{'mode':'smoke'},
                         {'total_steps':251046},{'budget_profile':'six-epoch'}]:
            with self.subTest(mutation=mutation),self.assertRaises(ValueError):
                validate_export_metadata({**meta,**mutation},data,validation)
        for mutation in [{'scope':'fixed-subset'},{'examples':256}]:
            with self.subTest(mutation=mutation),self.assertRaises(ValueError):
                validate_export_metadata(meta,data,{**validation,**mutation})

    def test_prefetch_order_and_bounded_consumption(self):
        consumed=[]
        class Engine:
            def generate_dflash_data(self, ids, attention, mask):
                consumed.append(ids)
                return SimpleNamespace(hidden_states=ids*10)
        stream=FeaturePrefetch(((i,(i,None,None)) for i in range(20)),Engine())
        iterator=iter(stream)
        try:
            for i in range(20):
                index,batch,features=next(iterator)
                self.assertEqual((index,features),(i,i*10))
                time.sleep(.001)
                self.assertLessEqual(len(consumed),i+2)
        finally:stream.close()
        self.assertEqual(consumed,list(range(20)))

    def test_budget_completion_never_implies_convergence(self):
        self.assertFalse(assess([])['converged'])
        rows=[{'event':'train','global_step':10000,'loss':3.,'grad_norm':1.,'lr':0.},
              {'event':'training_schedule_complete','global_step':10000,'mode':'full'}]
        rows += [{'event':'validation','scope':'fixed-subset','global_step':step,
                  'loss_example_mean':loss,'token_accuracy':.2} for step,loss in [(6000,5.),(8000,4.),(10000,3.)]]
        rows += [{'event':'validation','scope':'full','global_step':10000,'loss_example_mean':3.,'token_accuracy':.2}]
        self.assertFalse(assess(rows)['converged'])
        for row in rows:
            if row['event']=='validation':row['loss_example_mean']=3.
        self.assertTrue(assess(rows)['converged'])


if __name__=='__main__':unittest.main()
