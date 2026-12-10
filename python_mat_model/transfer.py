"""2. Разгон и перелёт: ограниченная задача трёх тел и сопряжённые коники."""
from common import *
from scipy.optimize import root

def real_transfer():
    # Километры для устойчивости метода стрельбы. Время подлёта задано (78 ч).
    E,M,D=ME/1e9,ML/1e9,D_E/1000; w=2*np.pi/(27.3217*86400)
    rp=(RE+H['transfer_perigee'])/1000; tf=78*3600
    target=(RL+H['braking_height'])/1000
    def moon(t,p):
        a=p+w*t; return D*np.array([np.cos(a),np.sin(a)]),D*w*np.array([-np.sin(a),np.cos(a)])
    def run(z,dense=False):
        p,v=z
        def rhs(t,y):
            r=y[:2]; q,_=moon(t,p); dr=r-q
            return np.r_[y[2:],-E*r/np.linalg.norm(r)**3-M*dr/max(np.linalg.norm(dr),100)**3-M*q/D**3]
        sol=solve_ivp(rhs,(0,tf),[rp,0,0,v],rtol=1e-10,atol=1e-10,method='DOP853',max_step=1800,dense_output=dense)
        q,u=moon(tf,p); return sol,sol.y[:2,-1]-q,sol.y[2:,-1]-u
    def residual(z):
        _,r,v=run(z); return [(np.linalg.norm(r)-target)/1000,(r[0]*v[1]-r[1]*v[0])/1000]
    fit=root(residual,[np.deg2rad(129.7),10.910],tol=1e-9)
    if not fit.success and np.linalg.norm(residual(fit.x))>1e-6: raise RuntimeError(fit.message)
    sol,r,v=run(fit.x,True)
    if np.dot(r,v)>=0: raise RuntimeError('Решение не соответствует подлёту')
    t=np.linspace(0,tf,700); y=sol.sol(t).T; moons=np.array([moon(x,fit.x[0])[0] for x in t]); dist=np.linalg.norm(y[:,:2]-moons,axis=1)*1000
    if np.min(dist)<target*1000-1: raise RuntimeError('Траектория пересекает заданную высоту раньше конца')
    return t,y,moons,dist,np.linalg.norm(v)*1000,fit.x[1]*1000,np.rad2deg(fit.x[0])

def main():
    a,d,s,b,e,info=inputs(__doc__)
    t,y,moons,dist,vr,vp,phase=real_transfer()
    rp=RE+H['transfer_perigee']; aa=(rp+RE+H['transfer_apogee'])/2
    va=orbit_v(ME,rp,aa); dvreal=va-circ(ME,rp)
    burn=s['tli_burn']; tli=burn['end_met']; soi=next(x['met'] for x in e if x['kind']=='soi_change' and x['body']=='Mun'); capture=s['braking_burn']['start_met']
    # Разгон и короткие коррекции уже окончились: выделяем действительно пассивный участок.
    corrections=[x for x in b if x['body']=='Kerbin' and tli<x['start_met']<soi]
    start=max([tli]+[x['end_met'] for x in corrections]); q=d[(d.met>start)&(d.met<soi)&(d.body=='Kerbin')].copy()
    # Сопряжённые коники: переход на Муну, новое начальное состояние в момент регистрации SOI.
    m=d[(d.met>=soi)&(d.met<capture)&(d.body=='Mun')].copy()
    tk=q.met.to_numpy()-q.met.iloc[0]; tm=m.met.to_numpy()-m.met.iloc[0]
    kcalc=coast(MK,state(q.iloc[0]),tk); mcalc=coast(MM,state(m.iloc[0],True),tm)
    kp=np.linalg.norm(kcalc[:,:3],axis=1); kv=np.linalg.norm(kcalc[:,3:],axis=1)
    mp=np.linalg.norm(mcalc[:,:3],axis=1); mv=np.linalg.norm(mcalc[:,3:],axis=1)
    obs_k=q.alt_sea.to_numpy()+RK; obs_m=m.alt_sea.to_numpy()+RM
    r0=nearest(d,burn['start_met']); r1=nearest(d,tli)
    # Удельная энергия после манёвра по апсидам; Δv ракетного уравнения — без гравитационных потерь.
    bk=d[(d.met>=burn['start_met'])&(d.met<=tli)]; dvk=integ(bk.met.to_numpy(),(bk.thrust/bk.mass).to_numpy())[-1]
    dv_rocket=G0*burn['isp_effective']*np.log(burn['mass_start']/burn['mass_end'])
    groups={
      'real_vs_model':[pair('Период эллипса после разгона','сут',H['period']/86400,period(ME,aa)/86400,'проверка согласованности','Апсиды заданы историческими данными.'),pair('Скорость подлёта на высоте 74,885 км','м/с',H['approach_speed'],vr,'сравнение','Время 78 ч и радиальность заданы; скорость — результат.'),pair('Время от разгона до подлёта','ч',None,t[-1]/3600,'задано','78 ч — допущение, не прогноз.'),pair('Импульс разгона','м/с',None,dvreal,'расчёт','Исторического измерения Δv разгона нет.')],
      'model_vs_ksp':[pair('Идеальный Δv разгона (Циолковский и лог)','м/с',dv_rocket,burn['delta_v'],'проверка согласованности','Лог использует ту же формулу.'),pair('Идеальный Δv разгона (интеграл и лог)','м/с',dvk,burn['delta_v'],'приближение','Краевые отсчёты могут не охватывать весь импульс.'),pair('Расстояние от Кербина в конце пассивного участка','км',kp[-1]/1000,obs_k[-1]/1000,'сравнение'),pair('Скорость относительно Кербина в конце участка','м/с',kv[-1],q.speed_orbital.iloc[-1],'сравнение'),pair('Расстояние от Муны перед захватом','км',mp[-1]/1000,obs_m[-1]/1000,'сравнение'),pair('Скорость относительно Муны перед захватом','м/с',mv[-1],m.speed_orbital.iloc[-1],'сравнение')],
      'real_vs_ksp':[pair('Старт → посадка','ч',H['total_time']/3600,s['launch_to_touchdown_time']/3600,'различие сценариев'),pair('Подлёт на 75 км, орбитальная скорость','м/с',H['approach_speed'],s['approach']['speed_orbital'],'несопоставимо','KSP уже после орбитального захвата; Луна-9 до торможения.'),pair('Длительность от разгона до посадки','ч',None,s['tli_to_touchdown_time']/3600,'нет точного исторического измерения'),pair('Коррекция Δv','м/с',71.2,None,'нет точного значения KSP','71,2 м/с — значение из исходного отчёта, отдельно не проверено; короткие импульсы в логах имеют нулевую зарегистрированную длительность.')]
    }
    fig,ax=plt.subplots(2,2,figsize=(11,8));fig.suptitle('2. Перелёт: историческая модель и телеметрия KSP')
    ax[0,0].plot(y[:,0]/1000,y[:,1]/1000,label='Модель Земля–Луна');ax[0,0].plot(moons[:,0]/1000,moons[:,1]/1000,':',label='Движение Луны');ax[0,0].scatter([0],[0],label='Земля');ax[0,0].set(xlabel='x, тыс. км',ylabel='y, тыс. км',aspect='equal');ax[0,0].legend(fontsize=8)
    ax[0,1].plot(t/3600,dist/1e6,label='Модель');ax[0,1].set(xlabel='Время от разгона, ч',ylabel='Расстояние до центра Луны, тыс. км');ax[0,1].legend()
    ax[1,0].plot(tk/3600,obs_k/1000,label='KSP');ax[1,0].plot(tk/3600,kp/1000,'--',label='Модель Кербина');ax[1,0].set(xlabel='Время от начала пассивного участка, ч',ylabel='Расстояние до Кербина, км');ax[1,0].legend()
    ax[1,1].plot(tm/3600,m.speed_orbital,label='KSP');ax[1,1].plot(tm/3600,mv,'--',label='Модель Муны');ax[1,1].set(xlabel='Время от входа в SOI, ч',ylabel='Орбитальная скорость, м/с');ax[1,1].legend()
    print(f'Реальная модель: фаза Луны {phase:.3f}°, скорость после разгона {vp:.3f} м/с, подлёт {vr:.3f} м/с.')
    print(f'KSP: TLI → SOI {(soi-tli)/3600:.3f} ч; TLI → первый тормозной манёвр {(capture-tli)/3600:.3f} ч.')
    save(a,'transfer',groups,[('graphs',fig)])
if __name__=='__main__': main()
