import unittest
from benchmark_aime25 import summarize_events

class TimingTest(unittest.TestCase):
    def test_excludes_earlier_fast_row_tokens_and_prefill(self):
        def e(i,t,n,finish=None,r=0):
            return dict(index=i,time=t,count=n,finish_reason=finish,retraction_count=r)
        events=[e(0,1,1),e(0,2,2),e(0,4,10),e(1,5,1),e(1,6,2),
                e(0,7,12,{'type':'stop'}),e(1,8,6,{'type':'stop'})]
        s=summarize_events(events,2)
        self.assertEqual(s['initial_counts'],[10,2])
        self.assertEqual(s['decode_tokens'],6)
        self.assertEqual(s['decode_seconds'],2)
        self.assertEqual(s['decode_tokens_per_second'],3)
        # Adding prefill latency to every observation does not alter decode.
        later=[dict(e,time=e['time']+100) for e in events]
        self.assertEqual(summarize_events(later,2)['decode_tokens_per_second'],3)
        events[-1]['retraction_count']=1
        self.assertFalse(summarize_events(events,2)['valid_pure_decode'])

if __name__=='__main__':unittest.main()
