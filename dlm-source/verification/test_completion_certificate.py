"""Adversarial guard/depth cases against complete graph reachability."""
import pytest
from stack_compiler.test_env_head import env_raw
from stack_compiler.test_lazy_h32 import full_window,assert_bounded_equivalent
from stack_compiler.native_v3.native_api import Vocabulary

@pytest.mark.parametrize('deltas,live',[((1,-1),True),((-1,1),False)])
def test_certificate_preserves_intermediate_depth_guards(deltas,live):
    p=env_raw([
        {'choices':[(1,0,0,-1)]},
        {'bytes':{97:[(2,deltas[0])]}},
        {'bytes':{98:[(3,deltas[1])]}},
        {'choices':[(4,3,0,-1)]},{'accept':True},
    ],[(0,0)])
    v=Vocabulary([b'a',b'b',b'ab',None]);t=p.prepare_tokens(v);s=p.session(tokens=t)
    actual=s.lazy_window(v,1,final=False)
    expected=full_window(s,v,s.start,1)
    assert_bounded_equivalent(actual,expected)
    assert (0 in actual.compact_copy()['terminal']) is live

@pytest.mark.parametrize('alternative,live',[(True,True),(False,False)])
def test_failed_cold_guard_never_proves_rejection(alternative,live):
    choices=[(3,3,0,-1)]
    if alternative:choices.append((3,3,1,-1))
    p=env_raw([
        {'choices':[(1,0,1,-1)]},{'bytes':{97:[(2,0)]}},
        {'choices':choices},{'accept':True},
    ],[(0,0),(0,0)])
    v=Vocabulary([b'a',None]);t=p.prepare_tokens(v);s=p.session(tokens=t)
    actual=s.lazy_window(v,1,final=False)
    expected=full_window(s,v,s.start,1)
    assert_bounded_equivalent(actual,expected)
    assert (0 in actual.compact_copy()['terminal']) is live
