"""Общие функции чтения телеметрии, сохранения таблиц и графиков (СИ)."""
from pathlib import Path
import argparse, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.integrate import cumulative_trapezoid, solve_ivp

ROOT = Path(__file__).resolve().parent
G0 = 9.80665
RE, ME = 6378100., 3.986004418e14
RL, ML = 1737400., 4.9028e12
RK, MK = 600000., 3.5316e12
RM, MM = 200000., 6.5138398e10
D_E, D_K = 384400000., 12000000.
H = dict(perigee=168000., apogee=219000., inclination=51.8,
         transfer_perigee=220000., transfer_apogee=500000000., period=14.96*86400,
         braking_height=74885., approach_speed=2600., cutoff_height=262.5,
         thrust=45500., isp=287., impact_speed=22/3.6, burn_time=48.,
         total_time=79*3600+3*60+53, capsule_mass=99.8)

def inputs(name):
    p=argparse.ArgumentParser(description=name)
    p.add_argument('--run',type=Path,default=ROOT/'runs/20261208_182557')
    p.add_argument('--out',type=Path,default=ROOT/'results')
    p.add_argument('--no-show',action='store_true',help='Только сохранить графики')
    a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
    d=pd.read_csv(a.run/'data.csv').sort_values('ut').drop_duplicates('met',keep='last').reset_index(drop=True)
    j=lambda name: json.loads((a.run/name).read_text(encoding='utf-8'))
    return a,d,j('summary.json'),j('burns.json'),j('events.json'),j('vessel_info.json')

def nearest(d,t):
    return d.iloc[(d.met-t).abs().argmin()]

def vec(r,prefix):
    return np.array([r[f'{prefix}_{k}'] for k in 'xyz'],dtype=float)

def state(r,moon=False):
    p,v=vec(r,'pos'),vec(r,'vel')
    if moon: p-=vec(r,'mun'); v-=np.array([r['mun_v'+k] for k in 'xyz'])
    return np.r_[p,v]

def orbit_v(mu,r,a): return np.sqrt(mu*(2/r-1/a))
def period(mu,a): return 2*np.pi*np.sqrt(a**3/mu)
def circ(mu,r): return np.sqrt(mu/r)

def coast(mu,y,t):
    def rhs(_,y):
        r=y[:3]; return np.r_[y[3:],-mu*r/np.linalg.norm(r)**3]
    return solve_ivp(rhs,(0,float(t[-1])),y,t_eval=t,rtol=1e-10,atol=1e-5,method='DOP853').y.T

def integ(t,y): return cumulative_trapezoid(y,t,initial=0.)

def pair(name,unit,first,second,kind,note=''):
    # Знак: второе значение минус первое; процент относительно первого.
    delta=None if first is None or second is None or kind=='несопоставимо' else second-first
    pct=None if delta is None or first==0 else 100*delta/first
    return dict(параметр=name,единица=unit,первое=first,второе=second,
                отклонение=delta,отклонение_проц=pct,статус=kind,примечание=note)

def save(a,name,groups,figs):
    for tag,rows in groups.items():
        frame=pd.DataFrame(rows)
        frame.to_csv(a.out/f'{name}_{tag}.csv',index=False,encoding='utf-8-sig',float_format='%.8g')
        print('\n'+tag+'\n'+frame.to_string(index=False,float_format=lambda x:f'{x:.4g}'))
    for suffix,fig in figs:
        fig.tight_layout(); fig.savefig(a.out/f'{name}_{suffix}.png',dpi=180,bbox_inches='tight')
    if not a.no_show: plt.show()
    plt.close('all')

plt.rcParams.update({'font.size':10,'axes.grid':True,'grid.alpha':.25,'figure.dpi':110})
