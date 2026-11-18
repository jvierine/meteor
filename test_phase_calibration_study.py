"""Injected phase drift recovery, including the explicitly fixed gradient gauge."""
import numpy as np
from phase_calibration_study import calibrate, K

rng = np.random.default_rng(118)
ang = np.deg2rad([0,15,75,135,195,255,315,0])
xy = np.zeros((16,2))
xy[:8] = np.column_stack([28*np.sin(ang),28*np.cos(ang)])
xy[0] = xy[7] = 0
pairs = np.array([(9,15),(9,10),(10,15),(7,1),(4,7),(6,5),(2,3),(7,2),(6,1),(5,7),(4,3),(7,3),(1,2),(6,7),(5,4),(6,2),(2,4),(4,6),(1,3),(3,5),(5,1),(1,4),(6,3),(5,2)])
delta = np.zeros(16)
delta[1:8] = np.deg2rad([25,-10,0,18,-24,15,-15])
baseline = K*(xy[pairs[:,1]]-xy[pairs[:,0]])
events=[]
for i in range(100):
    lm = np.tile(rng.normal(0,0.008,2),(5,1))
    lm += np.linspace(-0.003,0.003,5)[:,None]*np.array([1.,-0.2])
    # Calibration multiplies exp(i*(delta_b-delta_a)).
    z = np.exp(1j*(lm@baseline.T-delta[pairs[:,1]]+delta[pairs[:,0]]))
    events.append(dict(pairs=pairs,xy=xy,z=z,t=np.arange(5)*.001,snr=np.ones(5),peak=2,train=i%5!=0))
r = calibrate(events,np.arange(3,24),list(range(1,8)),3,5)
# A fitted plane and common phase are unobservable without an external source.
ch=np.arange(1,8)
diff=np.unwrap(r["phase"][ch]-delta[ch])
design=np.column_stack([np.ones(7),xy[ch]])
nonplanar=diff-design@np.linalg.lstsq(design,diff,rcond=None)[0]
assert np.max(np.abs(nonplanar))<np.deg2rad(0.2), np.rad2deg(nonplanar)
test=~r["train"][r["eid"]]
assert np.mean(r["after"][test,2]) > np.mean(r["before"][test,2])+0.01
assert np.mean(r["after"][test,2]) > .99999
print("PASS: injected nonplanar phase drift recovered; held-out coherence improved")
