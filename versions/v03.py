"""v03 tách sưởi và làm mát, đồng bộ lịch thêm 5 phút (tham chiếu v2.5)."""

import math

import numpy as np

from versions._thermal import mesh
from versions.v02 import AirPlan, RewardController, comfort_loss


class SeparatedController(RewardController):
    schedule_advance = 1 / 12
    prewarm_limit, prewarm_buffer = 1.35, .30
    flush_start, flush_wait_max, flush_out_min, flush_floor = 1.50, 4.6, 282., 1.20

    @staticmethod
    def flush_horizon(wait):
        return .75 * max(1, (wait - 1 / 12) * 12)

    def comfort_schedule(self, raw, soon, count, hour, day, wait):
        if not raw and wait <= 1 / 12 + .025:
            return soon is True or (soon is None and (day is None or day <= 4))
        if raw and self.end - 1 / 12 - .025 <= hour <= self.end + .03:
            return not (soon is False or (soon is None and hour >= self.end - 1 / 12 - .01))
        return raw

    def flush(self, zone, hour, day, now, soon):
        wait = self.until_open(hour, day)
        if now or not (self.flush_start <= hour <= 5.25 and .65 <= wait <= self.flush_wait_max) or (soon is False and wait <= .96):
            return None
        if self.cool_ewma < max(1200, 25 * self.nz, 2.2 * self.heat_ewma):
            return None
        temp, mass, outside = zone.temp, zone.mass, zone.outside
        if (mass.mean() <= self.high - .95 or temp.mean() <= self.high - 1.10
                or not self.flush_out_min <= outside < min(mass.mean(), temp.mean()) - 4.5 or temp.min() <= self.low + 1.35):
            return None
        cooling = (temp > self.high - .90) & (mass > self.high - .90) & (temp > outside + 4.5)
        if cooling.sum() < max(1, (temp.size + 1) // 2):
            return None
        damper = np.where(cooling, 1., .1)
        air = damper * (self.air * zone.flow * math.sqrt(.1))
        gain, tie, pull = self.thermal_terms(zone)
        after = (temp + gain * (air * outside + pull)) / (1 + gain * (air + tie))
        next_temp = (after + gain * pull) / (1 + gain * tie)
        morning = after + self.flush_horizon(wait) * np.minimum(0, next_temp - after)
        if after.min() <= self.low + self.flush_floor or morning.min() <= self.low + .85:
            return None
        return AirPlan(1, (200., self.sat_max, 0.), damper, air, outside, np.zeros(temp.size))

    def search(self, zone, electric, back, mode=0, grid=None):
        if mode != 1:
            return super().search(zone, electric, back, mode, grid)
        pressures = np.unique(self.coarse[0])
        ratios = [.7, 0.] if zone.outside > back + .2 else [.7]
        coarse = self.grid_cost(mesh(pressures, [self.sat_max], ratios), zone, electric, back, mode)
        pressure, sat, recirc = coarse[1].settings
        p_fine = np.unique(np.clip(pressure * np.array([.75, .88, 1., 1.12, 1.25]), 200, self.pst_max))
        fine = self.grid_cost(mesh(p_fine, [sat], [recirc]), zone, electric, back, mode)
        return min((coarse, fine), key=lambda result: result[0])

    @staticmethod
    def passive_costs(zone, drift):
        heat = comfort_loss(drift, zone.lo, np.inf) @ zone.weights
        cool = comfort_loss(drift, -np.inf, zone.hi) @ zone.weights
        return heat, cool

    def floor_reheat(self, zone, plan, active, drift, back, remaining):
        taper = np.clip((remaining - .15) / .75, 0, 1)
        if taper <= .05 or back - zone.outside < 14 or zone.water <= plan.supply + 2:
            return plan
        target = np.minimum(zone.hi - .50, zone.lo + .18 * taper)
        candidates = active & (drift < zone.temp - .005) & (drift < target)
        if not candidates.any():
            return plan
        lift = zone.water - plan.supply
        max_valve = (plan.heat / (self.coil * max(lift, 1.))).max()
        water_limit = self.coil * math.sqrt(min(16., max(5.5, max_valve**2))) * max(lift, 0.)
        discharge = plan.air * max(min(308.15, zone.water) - plan.supply, 0.)
        gain, tie, pull = self.thermal_terms(zone)
        required = (target - zone.temp) / gain + tie * target - pull + plan.air * (target - plan.supply)
        heat = np.clip(required, plan.heat, np.minimum(discharge, water_limit))
        return plan._replace(heat=np.where(candidates & (heat > plan.heat + 25), heat, plan.heat))

    def dispatch_reward(self, zone, electric, hour, day, now, soon, engaged, ahu):
        off = self.off(zone)
        if not engaged:
            return self.flush(zone, hour, day, now, soon) or off
        drift = self.passive(zone)
        heating, cooling = self.passive_costs(zone, drift)
        off_cost = heating + cooling
        if off_cost <= 0:
            return off
        active = (~self.release[zone.ids]) if now else np.ones(zone.ids.size, dtype=bool)
        mixed = True
        if now and active.any():
            actual = drift[active]
            mixed = (self.low - actual).max() > .04 and (actual - self.high).max() > .04
        mode = 0 if mixed else (1 if heating >= cooling else -1)
        flow = self.last_flow[zone.ids]
        back = (flow * zone.temp).sum() / max(flow.sum(), 1e-9)
        cost, plan, after = self.search(zone, electric, back, mode)
        if mode:
            opposite = after[active] - self.high if mode == 1 else self.low - after[active]
            if opposite.max() > .04:
                mode = 0
                cost, plan, after = self.search(zone, electric, back)
        if off_cost <= cost:
            if not now or not active.any():
                return off
            off_violation = np.maximum(self.low - drift[active], drift[active] - self.high).max()
            on_violation = np.maximum(self.low - after[active], after[active] - self.high).max()
            if not (off_violation > .22 and on_violation < off_violation - .08 and cost < 1.35 * off_cost):
                return off
        if now and mode == 1 and plan.chiller <= 1:
            return self.floor_reheat(zone, plan, active, drift, back, max(0., self.end - 1 / 12 - hour))
        return plan


Controller = SeparatedController
