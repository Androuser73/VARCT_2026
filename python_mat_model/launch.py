"""1. Выведение: орбитальная механика и бюджет скорости по телеметрии."""
from common import *

def main():
    a,d,s,b,e,info=inputs(__doc__)
    o=s['orbit_insertion']; end=o['met']; q=d[(d.met>=0)&(d.met<=end)].copy()
    last=nearest(d,end); r=RK+last.alt_sea
    ae=RE+(H['perigee']+H['apogee'])/2; ak=RK+(o['apoapsis']+o['periapsis'])/2
    ve=circ(ME,ae); vk=orbit_v(MK,r,ak); ck=circ(MK,ak)
    # Выигрыш от вращения Земли вдоль направления пуска; потери — оценка отчёта.
    rot=2*np.pi*RE/86164.1*np.cos(np.deg2rad(H['inclination']))
    budget=ve-rot+1500
    t=q.met.to_numpy(); dv=integ(t,(q.thrust/q.mass).to_numpy())
    flow=np.divide(q.thrust.to_numpy(),q.isp.to_numpy()*G0,out=np.zeros(len(q)),where=q.isp.to_numpy()>0)
    fuel=integ(t,flow); mass_lost=q.mass.iloc[0]-q.mass.iloc[-1]
    stage_drop=sum(x['mass_before']-x['mass'] for x in e if x['kind']=='stage' and x['met']<=end)
    # Нормированные скорость и средняя высота: масштабные различия не являются ошибкой.
    groups={
      'real_vs_model':[pair('Скорость на средней опорной орбите','м/с',None,ve,'нет исторического измерения','Высоты орбиты — вход модели.'),pair('Период опорной орбиты','с',None,period(ME,ae),'нет исторического измерения'),pair('Бюджет выведения','м/с',None,budget,'оценка','Потери 1500 м/с — допущение отчёта.')],
      'model_vs_ksp':[pair('Орбитальная скорость в момент регистрации','м/с',vk,o['speed_orbital'],'проверка согласованности','Vis-viva по измеренной высоте и апсидам; не независимая валидация.'),pair('Период','с',period(MK,ak),o['period'],'проверка согласованности'),pair('Убыль массы (топливо + сбросы)','кг',fuel[-1]+stage_drop,mass_lost,'приближение','Сбросы по events; шаг записи и начальный момент дают погрешность.')],
      'real_vs_ksp':[pair('Перигей','км',H['perigee']/1000,o['periapsis']/1000,'различие систем'),pair('Апогей','км',H['apogee']/1000,o['apoapsis']/1000,'различие систем'),pair('Средняя высота / радиус тела','1',(ae-RE)/RE,(ak-RK)/RK,'безразмерное сравнение'),pair('Наклонение','град',H['inclination'],o['inclination'],'различие сценариев'),pair('Орбитальная скорость','м/с',None,o['speed_orbital'],'нет исторического измерения')]
    }
    fig,ax=plt.subplots(2,2,figsize=(11,8)); fig.suptitle('1. Выведение на опорную орбиту')
    ax[0,0].plot(t,q.alt_sea/1000,label='KSP'); ax[0,0].set(xlabel='Время, с',ylabel='Высота, км');ax[0,0].legend()
    ax[0,1].plot(t,q.speed_orbital,label='KSP: орбитальная скорость'); ax[0,1].plot(t,dv,label='Модель: интеграл тяги / массы (идеальный Δv)'); ax[0,1].set(xlabel='Время, с',ylabel='м/с');ax[0,1].legend(fontsize=8)
    ax[1,0].plot(t,q.mass,label='KSP: масса'); ax[1,0].plot(t,q.mass.iloc[0]-fuel,label='Модель: масса без сбросов'); ax[1,0].set(xlabel='Время, с',ylabel='кг');ax[1,0].legend(fontsize=8)
    for R,mu,aa,lab in [(RE,ME,ae,'Земля: модель'),(RK,MK,ak,'Кербин: модель')]:
        h=np.linspace(0,.25,250); ax[1,1].plot(h,circ(mu,R*(1+h))/circ(mu,R),label=lab)
        ax[1,1].scatter((aa-R)/R,circ(mu,aa)/circ(mu,R))
    ax[1,1].scatter(last.alt_sea/RK,o['speed_orbital']/circ(MK,RK),marker='x',label='KSP: измерение');ax[1,1].set(xlabel='h / R',ylabel='v / √(μ/R)');ax[1,1].legend(fontsize=8)
    print(f'Стартовая масса KSP: {info["mass_total"]:.2f} кг; идеальный Δv до регистрации: {dv[-1]:.2f} м/с; топливо по интегралу: {fuel[-1]:.2f} кг')
    save(a,'launch',groups,[('graphs',fig)])
if __name__=='__main__': main()
