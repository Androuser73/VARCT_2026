"""3. Торможение: переменная масса и численное интегрирование движения."""
from common import *
from scipy.optimize import brentq

def real_braking():
    # Ось скорости направлена вниз. Масса после отделения боковых блоков неизвестна.
    F,I=H['thrust'],H['isp']; flow=F/(I*G0); h0,v0=H['braking_height'],H['approach_speed']; vcut=5. # допущение «несколько м/с»
    def solve(m0):
        def rhs(t,y):
            h,v,m=y; return [-v,ML/(RL+h)**2-F/m,-flow] #части из системы мат модели
        def stop(t,y):return y[1]-vcut #следующее всё это метод подбора массы
        stop.terminal=True;stop.direction=-1
        return solve_ivp(rhs,(0,min(100.,(m0-50)/flow)),[h0,v0,m0],events=stop,rtol=1e-10,atol=1e-8,dense_output=True,max_step=.25)
    def err(m):
        sol=solve(m)
        if not len(sol.t_events[0]): raise RuntimeError('Не достигнута скорость отсечки')
        return sol.y[0,-1]-H['cutoff_height']
    mass=brentq(err,900,1700); sol=solve(mass); t=np.linspace(0,sol.t[-1],300)
    return t,sol.sol(t),mass,flow

def replay(q,isp,ground):
    # Управление: тяга противоположна скорости относительно вращающейся Муны.
    # Направление тяги не измерено в надёжном формате, поэтому это гипотеза.
    t=q.met.to_numpy()-q.met.iloc[0]; u=q.thrust.to_numpy(); y0=np.r_[state(q.iloc[0],True),q.mass.iloc[0]]
    r0=RM+ground
    # Ось вращения определяется по орбитальному движению Муны (в системе kRPC).
    p=vec(q.iloc[0],'mun'); v=np.array([q.iloc[0]['mun_v'+k] for k in 'xyz']); axis=np.cross(p,v); omega=axis/np.linalg.norm(axis)*(2*np.pi/138984.) #получает положение и скорость муны, потом находит нормаль к орбитальной плоскости и далее умножает его на модуль угловой скорости, тем самым давая угловой скорости направление
    def rhs(ti,y):
        r,v,m=y[:3],y[3:6],y[6]; speed=v-np.cross(omega,r); F=np.interp(ti,t,u) #speed - расчёт относительной скорости
        return np.r_[v,-MM*r/np.linalg.norm(r)**3-F/max(m,1)*speed/max(np.linalg.norm(speed),.1),-F/(isp*G0)] #часть мат модели для части ксп в трёхмерном пространстве
    def contact(ti,y):return np.linalg.norm(y[:3])-r0
    contact.terminal=True;contact.direction=-1
    sol=solve_ivp(rhs,(0,t[-1]),y0,t_eval=t,events=contact,rtol=1e-7,atol=1e-5,max_step=.15) #решение системы уравнений до условного достижения грунта
    r,v,m=sol.y[:3].T,sol.y[3:6].T,sol.y[6]; rel=v-np.cross(np.broadcast_to(omega,r.shape),r)
    return sol.t,np.linalg.norm(r,axis=1)-RM,np.linalg.norm(rel,axis=1),m,sol

def main():
    a,d,s,b,e,info=inputs(__doc__); t,y,m0,flow=real_braking()
    # Масса подобрана по высоте отсечки; историческая масса в этот момент неизвестна.
    first=s['braking_burn']; touch=s['touchdown']; mun=d[(d.body=='Mun')&(d.met>=first['start_met'])&(d.met<=touch['met'])].copy()
    descent=next(x for x in e if x['kind']=='situation' and x.get('situation_to')=='sub_orbital' and x['body']=='Mun')
    q=d[(d.body=='Mun')&(d.met>=descent['met'])&(d.met<=touch['met'])].copy()
    # Отдельный расчёт финального спуска от первого основного посадочного торможения.
    final_burn=next(x for x in b if x['body']=='Mun' and x['start_met']>descent['met'] and x['duration']>0)
    q=q[q.met>=final_burn['start_met']].copy(); isp=next(x['isp_vac'] for x in info['engines'] if 'Terrier' in x['title'])
    tk,hk,vk,mk,sol=replay(q,isp,nearest(d,touch["met"]).alt_sea-nearest(d,touch["met"]).alt_surf); n=len(tk); end=q.iloc[n-1] #позволяет провести сравнение моделей
    burns=[x for x in b if x['body']=='Mun']; positive=[x for x in burns if x['duration']>0]
    durations=sum(x['duration'] for x in positive)
    mflow=np.divide(mun.thrust.to_numpy(),mun.isp.to_numpy()*G0,out=np.zeros(len(mun)),where=mun.isp.to_numpy()>0)
    fuel=integ(mun.met.to_numpy(),mflow)[-1]; massloss=mun.mass.iloc[0]-mun.mass.iloc[-1]
    groups={
      'real_vs_model':[pair('Время основного торможения','с',48.,t[-1],'сравнение','NASA Beyond Earth: 48 с до отсечки; другие источники: до касания.'),pair('Номинальное время работы двигателя','с',43.,t[-1],'справочное сравнение','43 с — номинал, не измерение этой миссии.'),pair('Высота отсечки','м',H['cutoff_height'],y[0,-1],'подгонка','262,5 м — середина диапазона 260–265 м, использована для подбора массы.'),pair('Масса после сброса боковых блоков','кг',None,m0,'оценка','Подобрана по условию высоты отсечки.'),pair('Расход топлива при основном торможении','кг',None,m0-y[2,-1],'расчёт'),pair('Скорость касания капсулы','м/с',H['impact_speed'],None,'не моделируется','Верньеры и амортизаторы не моделируются.')],
      'model_vs_ksp':[pair('Масса в конце моделируемого отрезка','кг',mk[-1],end.mass,'приближение','Тяга из телеметрии; расход по вакуумному Isp.'),pair('Высота над средним радиусом в конце отрезка','м',hk[-1],end.alt_sea,'приближение','Направление тяги — гипотеза ретроградного управления.'),pair('Скорость относительно поверхности в конце отрезка','м/с',vk[-1],end.speed_surface,'приближение'),pair('Расход массы от первого торможения до посадки','кг',fuel,massloss,'приближение','Интеграл F/(Isp*g0) по отсчётам.')],
      'real_vs_ksp':[pair('Скорость касания','м/с',H['impact_speed'],touch['speed_surface'],'различие сценариев','Капсула в амортизаторах против аппарата на опорах; KSP: зарегистрированное значение.'),pair('Высота первого торможения','км',H['braking_height']/1000,first['altitude_surface_start']/1000,'различие сценариев','Реальная высота над поверхностью и KSP alt_surf.'),pair('Первый тормозной манёвр','с',48.,first['duration'],'несопоставимо','Захват на орбиту KSP и прямое торможение Луны-9.'),pair('Суммарная длительность зарегистрированных импульсов у Муны','с',None,durations,'описание','Нулевые интервалы не включены.'),pair('Масса при посадке','кг',H['capsule_mass'],touch['mass'],'несопоставимо','Масса капсулы против массы целого игрового аппарата.')]
    }
    fig,ax=plt.subplots(2,3,figsize=(13,7.5));fig.suptitle('3. Торможение и посадка: разные сценарии')
    for i,(val,lab) in enumerate([(y[0]/1000,'Высота, км'),(y[1],'Скорость спуска, м/с'),(y[2],'Масса, кг')]):
        ax[0,i].plot(t,val,label='Луна-9: модель');ax[0,i].set(xlabel='Время, с',ylabel=lab);ax[0,i].legend(fontsize=8)
    ax[0,0].scatter([0,48],[H['braking_height']/1000,H['cutoff_height']/1000],marker='x',label='NASA: контрольные точки');ax[0,0].legend(fontsize=8)
    ax[0,1].scatter([0],[H['approach_speed']],marker='x',label='NASA: начальное значение');ax[0,1].legend(fontsize=8)
    tq=q.met-q.met.iloc[0]
    for i,(obs,model,lab) in enumerate([(q.alt_sea,hk,'Высота над средним радиусом, м'),(q.speed_surface,vk,'Скорость относительно поверхности, м/с'),(q.mass,mk,'Масса, кг')]):
        ax[1,i].plot(tq,obs,label='KSP');ax[1,i].plot(tk,model,'--',label='Модель KSP');ax[1,i].set(xlabel='Время финального спуска, с',ylabel=lab);ax[1,i].legend(fontsize=8)
    fig2,bx=plt.subplots(3,1,figsize=(10,8),sharex=True);fig2.suptitle('KSP: от захвата на орбиту до посадки')
    tt=mun.met-first['start_met'];
    for axis,values,lab in zip(bx,[mun.alt_sea/1000,mun.speed_surface,mun.thrust/1000],['Высота, км','Скорость, м/с','Тяга, кН']):
        axis.plot(tt,values);axis.set_ylabel(lab)
    bx[-1].set_xlabel('Время от первого торможения, с')
    print(f'Луна-9: масса начала {m0:.2f} кг, расход {flow:.3f} кг/с, время {t[-1]:.3f} с, топливо {m0-y[2,-1]:.2f} кг.')
    print(f'KSP: импульсов у Муны {len(burns)}, ненулевых {len(positive)}, сумма длительностей {durations:.2f} с.')
    if len(sol.t_events[0]):
        print(f'Модель KSP пересекла условный уровень грунта на t={sol.t_events[0][0]:.2f} с; это не подтверждение мягкой посадки.')
    else: print('Модель KSP дошла до конца интервала; успешная посадка модели не гарантируется.')
    save(a,'landing',groups,[('graphs',fig),('full_ksp',fig2)])
if __name__=='__main__':main()
