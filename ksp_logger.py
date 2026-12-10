# -*- coding: utf-8 -*-
"""
ksp_logger.py — сбор данных из Kerbal Space Program через kRPC для отчёта и матмодели.

Запуск (KSP запущен, на корабле стоит на ВПП/стартовом столе, в kRPC нажато «Start server»):
    python ksp_logger.py
    python ksp_logger.py --rate 2 --outdir runs --approach-alt 75000

Остановка: Ctrl+C (или само завершается после посадки/гибели корабля, если не указан --no-autostop).

Что получается в папке runs/<дата_время>/:
    data.csv         — телеметрия (одна строка на отсчёт игрового времени)
    events.json      — события: смены ступеней, ситуации, сферы влияния, включения/выключения двигателей
    burns.json       — все участки работы двигателей: длительность, массы, импульс, Δv
    vessel_info.json — состав корабля на старте: массы, двигатели, ступени
    summary.json     — итоговые величины (максимумы, орбита, разгон, торможение, касание)
    tables.md        — готовые значения для таблиц отчёта (главы 6 и 7)

Системы координат: поля pos_*/vel_* записаны в НЕВРАЩАЮЩЕЙСЯ системе координат Кербина
(начало — центр Кербина, ось y — на север, x и z лежат в плоскости экватора). Положение и скорость
Муны записаны в той же системе, поэтому плоскую модель «Земля–Луна» можно сравнивать напрямую.
"""
import argparse
import csv
import json
import math
import os
import sys
import time
from datetime import datetime

G0 = 9.80665


# =====================================================================================
#  Часть 1. Анализ потока отсчётов (не зависит от kRPC — можно проверить на тестовых данных)
# =====================================================================================
def norm(v):
    return math.sqrt(sum(c * c for c in v))


class Analyzer:
    """Принимает словари-отсчёты по порядку времени и накапливает события, участки тяги и итоги."""

    def __init__(self, approach_alt=75000.0, burn_gap=2.0, thrust_eps=1.0):
        self.approach_alt = approach_alt
        self.burn_gap = burn_gap          # с игрового времени: пауза между включениями, после которой участок считается новым
        self.thrust_eps = thrust_eps      # Н: тяга выше порога = двигатель работает
        self.events = []
        self.burns = []
        self.prev = None
        self.first = None
        self.cur = None                   # текущий участок тяги
        self.max = {}
        self.orbit_insertion = None
        self.approach = None
        self.touchdown = None
        self.landed_on = None

    # ---- события ----
    def _event(self, kind, s, **extra):
        e = dict(kind=kind, ut=s["ut"], met=s["met"], body=s["body"], mass=s["mass"],
                 altitude=s["alt_sea"], speed_surface=s["speed_surface"], speed_orbital=s["speed_orbital"])
        e.update(extra)
        self.events.append(e)

    def _upd_max(self, key, value, s):
        if key not in self.max or value > self.max[key]["value"]:
            self.max[key] = dict(value=value, met=s["met"], altitude=s["alt_sea"])

    # ---- участки тяги ----
    def _burn_update(self, s):
        p = self.prev
        active = s["thrust"] > self.thrust_eps
        c = self.cur
        if active:
            if c is None:
                c = self.cur = dict(
                    start_met=s["met"], start_ut=s["ut"], body=s["body"], stage_start=s["stage"],
                    m0=s["mass"], alt_start=s["alt_surf"], alt_sea_start=s["alt_sea"],
                    speed_surface_start=s["speed_surface"], speed_orbital_start=s["speed_orbital"],
                    vspeed_start=s["vspeed"], impulse=0.0, last_active_ut=s["ut"], last_active_mass=s["mass"],
                    last_active_met=s["met"], last_thrust=s["thrust"], thrust_max=s["thrust"], isp_sum=0.0, n=0)
                self._event("burn_start", s, thrust=s["thrust"], throttle=s["throttle"], stage=s["stage"])
            else:
                dt = s["ut"] - c["last_active_ut"]
                if dt <= self.burn_gap:
                    c["impulse"] += 0.5 * (c["last_thrust"] + s["thrust"]) * dt
                c["last_active_ut"] = s["ut"]
                c["last_active_mass"] = s["mass"]
                c["last_active_met"] = s["met"]
                c["last_thrust"] = s["thrust"]
                c["thrust_max"] = max(c["thrust_max"], s["thrust"])
            c["isp_sum"] += s["isp"]
            c["n"] += 1
            c["stage_end"] = s["stage"]
            c["alt_end"] = s["alt_surf"]
            c["speed_surface_end"] = s["speed_surface"]
            c["speed_orbital_end"] = s["speed_orbital"]
            c["body_end"] = s["body"]
        elif c is not None and s["ut"] - c["last_active_ut"] > self.burn_gap:
            self._close_burn(s)

    def _close_burn(self, s=None):
        c = self.cur
        if c is None:
            return
        dur = c["last_active_ut"] - c["start_ut"]
        dm = c["m0"] - c["last_active_mass"]
        dv = None
        isp_eff = None
        if dm > 1e-9 and c["impulse"] > 0:
            isp_eff = c["impulse"] / dm / G0
            dv = c["impulse"] / dm * math.log(c["m0"] / c["last_active_mass"])
        self.burns.append(dict(
            index=len(self.burns) + 1, body=c["body"], start_met=c["start_met"], end_met=c["last_active_met"],
            duration=dur, stage_start=c["stage_start"], stage_end=c.get("stage_end"),
            mass_start=c["m0"], mass_end=c["last_active_mass"], propellant_used=dm,
            thrust_max=c["thrust_max"], isp_effective=isp_eff, delta_v=dv,
            altitude_surface_start=c["alt_start"], altitude_surface_end=c.get("alt_end"),
            speed_surface_start=c["speed_surface_start"], speed_surface_end=c.get("speed_surface_end"),
            speed_orbital_start=c["speed_orbital_start"], speed_orbital_end=c.get("speed_orbital_end"),
            vspeed_start=c["vspeed_start"]))
        self._event_raw("burn_end", c)
        self.cur = None

    def _event_raw(self, kind, c):
        self.events.append(dict(kind=kind, met=c["last_active_met"], ut=c["last_active_ut"], body=c.get("body_end"),
                                mass=c["last_active_mass"]))

    # ---- основной вход ----
    def push(self, s):
        if self.first is None:
            self.first = s
            self._event("start", s, situation=s["situation"])
        p = self.prev
        if p is not None:
            if s["stage"] != p["stage"]:
                self._event("stage", s, stage_from=p["stage"], stage_to=s["stage"], mass_before=p["mass"])
            if s["situation"] != p["situation"]:
                self._event("situation", s, situation_from=p["situation"], situation_to=s["situation"])
                if s["situation"] in ("landed", "splashed") and p["situation"] not in ("landed", "splashed", "pre_launch"):
                    self.touchdown = dict(met=s["met"], body=s["body"], speed_surface=p["speed_surface"],
                                          vspeed=p["vspeed"], hspeed=p["hspeed"], alt_surf=p["alt_surf"],
                                          mass=s["mass"], situation=s["situation"])
                    self.landed_on = s["body"]
            if s["body"] != p["body"]:
                self._event("soi_change", s, body_from=p["body"], body_to=s["body"])
        self._burn_update(s)

        # орбита (периапсис выше атмосферы, на Кербине)
        if (self.orbit_insertion is None and s["body"] == "Kerbin" and s["situation"] == "orbiting"
                and s["periapsis"] > 70000.0):
            self.orbit_insertion = dict(met=s["met"], speed_orbital=s["speed_orbital"], apoapsis=s["apoapsis"],
                                        periapsis=s["periapsis"], mass=s["mass"], period=s["period"],
                                        inclination=s["inclination"], eccentricity=s["eccentricity"])
            self._event("orbit_insertion", s, apoapsis=s["apoapsis"], periapsis=s["periapsis"])

        # подход к небесному телу, отличному от Кербина: первый отсчёт ниже заданной высоты
        if self.approach is None and s["body"] != "Kerbin" and s["alt_surf"] <= self.approach_alt and p is not None:
            self.approach = dict(met=s["met"], body=s["body"], altitude=s["alt_surf"],
                                 speed_surface=s["speed_surface"], speed_orbital=s["speed_orbital"],
                                 vspeed=s["vspeed"], mass=s["mass"])
            self._event("approach_altitude", s, target_altitude=self.approach_alt)

        # максимумы
        self._upd_max("altitude_sea", s["alt_sea"], s)
        self._upd_max("speed_surface", s["speed_surface"], s)
        self._upd_max("speed_orbital", s["speed_orbital"], s)
        self._upd_max("g_force", s["g_force"], s)
        self._upd_max("dynamic_pressure", s["dyn_pressure"], s)
        if s["body"] == "Kerbin":
            self._upd_max("apoapsis", s["apoapsis"], s)
        self.prev = s

    def finish(self):
        if self.cur is not None:
            self._close_burn()
        return self.summary()

    # ---- итоги ----
    def _pick_tli(self):
        """Разгон к Муне: первый после выхода на орбиту участок на Кербине с Δv > 500 м/с, после которого
        аппарат переходит в СВ Муны. Если перехода не было — первый такой участок. Эвристика: проверьте по burns.json."""
        soi_met = None
        for e in self.events:
            if e["kind"] == "soi_change" and e.get("body_to") not in (None, "Kerbin"):
                soi_met = e["met"]
                break
        cands = [b for b in self.burns if b["body"] == "Kerbin" and b["delta_v"] and b["delta_v"] > 500
                 and (self.orbit_insertion is None or b["start_met"] >= self.orbit_insertion["met"])]
        if not cands:
            return None
        if soi_met is not None:
            before = [b for b in cands if b["end_met"] <= soi_met]
            if before:
                return before[-1]
        return cands[0]

    def _pick_braking(self):
        """Торможение: первый участок тяги вне Кербина с Δv > 100 м/с, начавшийся до касания."""
        for b in self.burns:
            if b["body"] != "Kerbin" and b["delta_v"] and b["delta_v"] > 100:
                return b
        return None

    def summary(self):
        tli = self._pick_tli()
        brk = self._pick_braking()
        out = dict(
            flight_duration=(self.prev["met"] if self.prev else None),
            max=self.max,
            orbit_insertion=self.orbit_insertion,
            tli_burn=tli,
            approach=self.approach,
            braking_burn=brk,
            touchdown=self.touchdown,
            landed_on=self.landed_on,
            burn_count=len(self.burns),
        )
        if tli:
            end = tli["end_met"]
            out["tli_to_touchdown_time"] = (self.touchdown["met"] - end) if self.touchdown else None
            out["launch_to_touchdown_time"] = self.touchdown["met"] if self.touchdown else None
        return out


# =====================================================================================
#  Часть 2. Таблицы для отчёта
# =====================================================================================
def fmt(x, d=2, unit=""):
    if x is None:
        return "—"
    return (f"{x:.{d}f}".replace(".", ",") + (" " + unit if unit else "")).strip()


def build_tables(info, summ):
    L = []
    L.append("# Значения для таблиц отчёта (из KSP)\n")
    L.append("## 6.2. Состав виртуальной модели (по ступеням)\n")
    L.append("| Ступень (decouple_stage) | Масса, кг | Сухая масса, кг | Двигатели | Тяга (вак.), кН | Isp (вак.), с |")
    L.append("|---|---|---|---|---|---|")
    for st in info["stages"]:
        L.append("| {stage} | {mass} | {dry} | {eng} | {thr} | {isp} |".format(
            stage=st["decouple_stage"], mass=fmt(st["mass"], 0), dry=fmt(st["dry_mass"], 0),
            eng="; ".join(st["engines"]) or "—", thr=fmt(st["thrust_vac"] / 1000.0 if st["thrust_vac"] else None, 1),
            isp=fmt(st["isp_vac"], 0)))
    L.append(f"\nВсего: масса на старте {fmt(info['mass_total'], 0)} кг, сухая масса {fmt(info['dry_mass_total'], 0)} кг, "
             f"деталей {info['part_count']}.\n")

    L.append("## 6.4. Результаты симуляции\n")
    oi, tli, ap, brk, td = summ["orbit_insertion"], summ["tli_burn"], summ["approach"], summ["braking_burn"], summ["touchdown"]
    rows = [
        ("Скорость на орбите ИСЗ (в момент выхода на орбиту)", fmt(oi["speed_orbital"] / 1000, 3, "км/с") if oi else None,
         f"орбита {fmt(oi['periapsis'] / 1000, 0)}×{fmt(oi['apoapsis'] / 1000, 0)} км, i={fmt(oi['inclination'], 1)}°" if oi else ""),
        ("Импульс разгона Δv", fmt(tli["delta_v"] / 1000, 3, "км/с") if tli else None,
         f"участок №{tli['index']}, {fmt(tli['duration'], 0)} с" if tli else ""),
        ("Время перелёта (от конца разгона до касания)", fmt(summ.get("tli_to_touchdown_time", None) / 3600, 1, "ч")
         if summ.get("tli_to_touchdown_time") is not None else None, ""),
        ("Скорость подхода (на заданной высоте)", fmt(ap["speed_surface"] / 1000, 3, "км/с") if ap else None,
         f"высота {fmt(ap['altitude'] / 1000, 0)} км, относительно поверхности, {ap['body']}" if ap else ""),
        ("Масса в начале торможения", fmt(brk["mass_start"], 0, "кг") if brk else None,
         f"высота {fmt(brk['altitude_surface_start'] / 1000, 1)} км" if brk else ""),
        ("Время работы тормозного двигателя", fmt(brk["duration"], 1, "с") if brk else None,
         f"Δv {fmt(brk['delta_v'], 0)} м/с, топлива {fmt(brk['propellant_used'], 0)} кг" if brk else ""),
        ("Скорость касания", fmt(td["speed_surface"], 1, "м/с") if td else None,
         f"верт. {fmt(abs(td['vspeed']), 1)} м/с, гориз. {fmt(td['hspeed'], 1)} м/с" if td else ""),
    ]
    L.append("| Величина | KSP | Примечание |")
    L.append("|---|---|---|")
    for a, b, c in rows:
        L.append(f"| {a} | {b if b else '—'} | {c} |")

    L.append("\n## Сравнение (столбец KSP для главы 7)\n")
    L.append("| Величина | KSP |")
    L.append("|---|---|")
    L.append(f"| Скорость подхода, км/с | {fmt(ap['speed_surface'] / 1000, 2) if ap else '—'} |")
    L.append(f"| Масса при включении тормозного двигателя, кг | {fmt(brk['mass_start'], 0) if brk else '—'} |")
    L.append(f"| Время работы тормозного двигателя, с | {fmt(brk['duration'], 1) if brk else '—'} |")
    L.append(f"| Поправка скорости при коррекции, м/с | см. burns.json (участки между разгоном и торможением) |")

    mx = summ["max"]
    L.append("\n## Максимумы\n")
    for k, name, d, u in (("altitude_sea", "Максимальная высота", 0, "м"), ("speed_surface", "Макс. скорость (поверхн.)", 0, "м/с"),
                          ("speed_orbital", "Макс. скорость (орбитальн.)", 0, "м/с"), ("g_force", "Макс. перегрузка", 2, "g"),
                          ("dynamic_pressure", "Макс. скоростной напор (max Q)", 0, "Па")):
        if k in mx:
            L.append(f"- {name}: {fmt(mx[k]['value'], d, u)} (t = {fmt(mx[k]['met'], 0)} с, высота {fmt(mx[k]['altitude'], 0)} м)")
    L.append("\n## Все участки работы двигателей\n")
    L.append("| № | Тело | Старт, с | Длит., с | Масса нач→кон, кг | Δv, м/с | Isp эфф., с |")
    L.append("|---|---|---|---|---|---|---|")
    return L


# =====================================================================================
#  Часть 3. Подключение к KSP через kRPC
# =====================================================================================
SITUATIONS = {
    "pre_launch": "pre_launch", "landed": "landed", "splashed": "splashed", "flying": "flying",
    "sub_orbital": "sub_orbital", "orbiting": "orbiting", "escaping": "escaping", "docked": "docked",
}

COLUMNS = [
    "ut", "met", "body", "situation", "stage", "mass", "dry_mass", "thrust", "available_thrust", "isp", "vac_isp",
    "throttle", "alt_sea", "alt_surf", "speed_surface", "vspeed", "hspeed", "speed_orbital", "g_force",
    "dyn_pressure", "density", "mach", "pitch", "heading", "apoapsis", "periapsis", "eccentricity", "sma",
    "inclination", "period", "liquid_fuel", "oxidizer", "solid_fuel", "monoprop", "electric",
    "pos_x", "pos_y", "pos_z", "vel_x", "vel_y", "vel_z", "mun_x", "mun_y", "mun_z", "mun_vx", "mun_vy", "mun_vz",
    "dist_mun", "lat", "lon",
]


class KspSource:
    def __init__(self, address, rpc_port, stream_port, moon_name="Mun"):
        import krpc
        self.conn = krpc.connect(name="Luna9 logger", address=address, rpc_port=rpc_port, stream_port=stream_port)
        self.sc = self.conn.space_center
        self.vessel = self.sc.active_vessel
        self.kerbin = self.sc.bodies["Kerbin"]
        self.moon = self.sc.bodies.get(moon_name)
        self.kref = self.kerbin.non_rotating_reference_frame
        self.body = None
        self.s = {}
        self._build_static_streams()
        self._build_body_streams()

    def _st(self, *a):
        return self.conn.add_stream(*a)

    def _build_static_streams(self):
        v, sc, c = self.vessel, self.sc, self.conn
        o = v.orbit
        self.s.update(
            ut=self._st(getattr, sc, "ut"), met=self._st(getattr, v, "met"), mass=self._st(getattr, v, "mass"),
            dry_mass=self._st(getattr, v, "dry_mass"), thrust=self._st(getattr, v, "thrust"),
            available_thrust=self._st(getattr, v, "available_thrust"), isp=self._st(getattr, v, "specific_impulse"),
            vac_isp=self._st(getattr, v, "vacuum_specific_impulse"), situation=self._st(getattr, v, "situation"),
            throttle=self._st(getattr, v.control, "throttle"), stage=self._st(getattr, v.control, "current_stage"),
            speed_orbital=self._st(getattr, o, "speed"), apoapsis=self._st(getattr, o, "apoapsis_altitude"),
            periapsis=self._st(getattr, o, "periapsis_altitude"), eccentricity=self._st(getattr, o, "eccentricity"),
            sma=self._st(getattr, o, "semi_major_axis"), inclination=self._st(getattr, o, "inclination"),
            period=self._st(getattr, o, "period"), body_obj=self._st(getattr, o, "body"),
            pos=self._st(v.position, self.kref), vel=self._st(v.velocity, self.kref),
            liquid_fuel=self._st(v.resources.amount, "LiquidFuel"), oxidizer=self._st(v.resources.amount, "Oxidizer"),
            solid_fuel=self._st(v.resources.amount, "SolidFuel"), monoprop=self._st(v.resources.amount, "MonoPropellant"),
            electric=self._st(v.resources.amount, "ElectricCharge"),
        )
        if self.moon is not None:
            self.s["mun_pos"] = self._st(self.moon.position, self.kref)
            self.s["mun_vel"] = self._st(self.moon.velocity, self.kref)

    def _build_body_streams(self):
        """Потоки полёта привязаны к вращающейся системе координат текущего тела — пересоздаём при смене СВ."""
        for k in ("alt_sea", "alt_surf", "speed_surface", "vspeed", "hspeed", "g_force", "dyn_pressure", "density",
                  "mach", "pitch", "heading", "lat", "lon"):
            if k in self.s:
                try:
                    self.s[k].remove()
                except Exception:
                    pass
        body = self.vessel.orbit.body
        fl = self.vessel.flight(body.reference_frame)
        g = lambda name: self._st(getattr, fl, name)
        self.s.update(alt_sea=g("mean_altitude"), alt_surf=g("surface_altitude"), speed_surface=g("speed"),
                      vspeed=g("vertical_speed"), hspeed=g("horizontal_speed"), g_force=g("g_force"),
                      dyn_pressure=g("dynamic_pressure"), density=g("atmosphere_density"), mach=g("mach"),
                      pitch=g("pitch"), heading=g("heading"), lat=g("latitude"), lon=g("longitude"))
        self.body = body

    def sample(self):
        s = self.s
        body = s["body_obj"]()
        if body != self.body:
            self._build_body_streams()
        out = {k: s[k]() for k in COLUMNS if k in s and k not in ("body", "situation")}
        out["body"] = self.body.name
        out["situation"] = str(s["situation"]()).split(".")[-1]
        for i, ax in enumerate("xyz"):
            out["pos_" + ax] = s["pos"]()[i]
            out["vel_" + ax] = s["vel"]()[i]
        if "mun_pos" in s:
            mp, mv, p = s["mun_pos"](), s["mun_vel"](), s["pos"]()
            for i, ax in enumerate("xyz"):
                out["mun_" + ax] = mp[i]
            for i, ax in enumerate(("vx", "vy", "vz")):
                out["mun_" + ax] = mv[i]
            out["dist_mun"] = norm([p[i] - mp[i] for i in range(3)])
        else:
            out.update({k: float("nan") for k in COLUMNS if k.startswith("mun_") or k == "dist_mun"})
        return out

    def ut(self):
        return self.s["ut"]()

    def vessel_info(self):
        v = self.vessel
        stages = {}
        engines = []
        for part in v.parts.all:
            st = stages.setdefault(part.decouple_stage, dict(decouple_stage=part.decouple_stage, mass=0.0, dry_mass=0.0,
                                                             parts=0, engines=[], thrust_vac=0.0, isp_num=0.0, isp_den=0.0))
            st["mass"] += part.mass
            st["dry_mass"] += part.dry_mass
            st["parts"] += 1
            if part.engine is not None:
                e = part.engine
                try:
                    thr = e.max_vacuum_thrust
                    isp = e.vacuum_specific_impulse
                    asl_isp = e.kerbin_sea_level_specific_impulse
                except Exception:
                    thr, isp, asl_isp = 0.0, 0.0, 0.0
                st["engines"].append(part.title)
                st["thrust_vac"] += thr
                if isp and thr:
                    st["isp_num"] += thr
                    st["isp_den"] += thr / isp
                engines.append(dict(title=part.title, stage=part.stage, decouple_stage=part.decouple_stage,
                                    thrust_vac=thr, isp_vac=isp, isp_asl=asl_isp, mass=part.mass, dry_mass=part.dry_mass))
        stage_list = []
        for k in sorted(stages, reverse=True):
            st = stages[k]
            st["isp_vac"] = (st["isp_num"] / st["isp_den"]) if st["isp_den"] else None
            for t in ("isp_num", "isp_den"):
                st.pop(t)
            # одинаковые двигатели сворачиваем в «N × название»
            names = {}
            for n in st["engines"]:
                names[n] = names.get(n, 0) + 1
            st["engines"] = [f"{c}× {n}" for n, c in names.items()]
            stage_list.append(st)
        return dict(name=v.name, mass_total=v.mass, dry_mass_total=v.dry_mass, part_count=len(v.parts.all),
                    stages=stage_list, engines=engines)


# =====================================================================================
#  Часть 4. Главный цикл
# =====================================================================================
def run(args):
    outdir = os.path.join(args.outdir, datetime.now().strftime("%Y%m%d_%H%M%S"))
    os.makedirs(outdir, exist_ok=True)
    print(f"[i] подключаюсь к kRPC {args.address}:{args.rpc_port} ...")
    src = KspSource(args.address, args.rpc_port, args.stream_port)
    info = src.vessel_info()
    with open(os.path.join(outdir, "vessel_info.json"), "w", encoding="utf-8") as fh:
        json.dump(info, fh, ensure_ascii=False, indent=2)
    print(f"[i] корабль «{info['name']}»: масса {info['mass_total']:.0f} кг, деталей {info['part_count']}. Запись в {outdir}")
    print("[i] жду отсчётов; остановка — Ctrl+C")

    an = Analyzer(approach_alt=args.approach_alt)
    f = open(os.path.join(outdir, "data.csv"), "w", newline="", encoding="utf-8")
    w = csv.DictWriter(f, fieldnames=COLUMNS)
    w.writeheader()
    next_t = None
    last_ut = 0.0
    rows = 0
    try:
        while True:
            try:
                ut = src.ut()
            except Exception as ex:           # корабль уничтожен / сцена сменилась
                print(f"[!] связь с кораблём потеряна: {ex}")
                break
            if next_t is None or ut < last_ut - 1.0:      # первый отсчёт или откат времени (quickload)
                next_t = ut
            last_ut = ut
            if ut + 1e-9 >= next_t:
                s = src.sample()
                w.writerow({k: s.get(k) for k in COLUMNS})
                an.push(s)
                rows += 1
                near_ground = (s["body"] != "Kerbin" or s["situation"] in ("flying", "sub_orbital")) \
                    and s["alt_surf"] < args.fast_below and s["vspeed"] < 0 and s["situation"] not in ("landed", "splashed")
                step = 1.0 / (args.fast_rate if near_ground else args.rate)
                next_t = ut + step
                if rows % 100 == 0:
                    f.flush()
                if (not args.no_autostop) and s["situation"] in ("landed", "splashed") and an.touchdown \
                        and s["met"] - an.touchdown["met"] > args.after_landing:
                    print("[i] посадка зафиксирована — останавливаю запись")
                    break
            else:
                time.sleep(0.005)
    except KeyboardInterrupt:
        print("\n[i] остановлено пользователем")
    finally:
        f.flush()
        f.close()

    summ = an.finish()
    with open(os.path.join(outdir, "events.json"), "w", encoding="utf-8") as fh:
        json.dump(an.events, fh, ensure_ascii=False, indent=2)
    with open(os.path.join(outdir, "burns.json"), "w", encoding="utf-8") as fh:
        json.dump(an.burns, fh, ensure_ascii=False, indent=2)
    with open(os.path.join(outdir, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summ, fh, ensure_ascii=False, indent=2)
    lines = build_tables(info, summ)
    for b in an.burns:
        lines.append("| {i} | {body} | {st} | {d} | {m0}→{m1} | {dv} | {isp} |".format(
            i=b["index"], body=b["body"], st=fmt(b["start_met"], 0), d=fmt(b["duration"], 1),
            m0=fmt(b["mass_start"], 0), m1=fmt(b["mass_end"], 0), dv=fmt(b["delta_v"], 0), isp=fmt(b["isp_effective"], 0)))
    with open(os.path.join(outdir, "tables.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\n[i] строк телеметрии: {rows}. Файлы — в {outdir}")


def parse():
    p = argparse.ArgumentParser(description="Логгер данных KSP через kRPC")
    p.add_argument("--address", default="127.0.0.1")
    p.add_argument("--rpc-port", type=int, default=50000)
    p.add_argument("--stream-port", type=int, default=50001)
    p.add_argument("--outdir", default="runs")
    p.add_argument("--rate", type=float, default=1.0, help="частота записи, Гц игрового времени (по умолчанию 1)")
    p.add_argument("--fast-rate", type=float, default=20.0, help="частота у поверхности при снижении, Гц")
    p.add_argument("--fast-below", type=float, default=500.0, help="высота над поверхностью, ниже которой пишем часто, м")
    p.add_argument("--approach-alt", type=float, default=75000.0,
                   help="высота над поверхностью Муны для строки «скорость подхода», м")
    p.add_argument("--after-landing", type=float, default=10.0, help="сколько секунд писать после касания")
    p.add_argument("--no-autostop", action="store_true", help="не останавливаться после посадки")
    return p.parse_args()


if __name__ == "__main__":
    run(parse())
