"""v04 dùng xung điều hòa hai bước và cho phép trôi nhiệt sau xung (tham chiếu v03)."""

import numpy as np

from versions.v02 import RewardController
from versions.v03 import SeparatedController


class PulseController(SeparatedController):
    schedule_advance = 0.
    prewarm_limit, prewarm_buffer = 1.05, .35
    comfort_schedule = RewardController.comfort_schedule
    flush = RewardController.flush

    def pulse(self, zone, electric, back, mode, active, cost, plan):
        gain, tie = self.gain[zone.ids], self.tie[zone.ids]
        pull = zone.load + tie * zone.mass
        lo, hi = zone.lo, zone.hi
        if mode == 1:
            required = (1 + gain * tie) * lo - gain * pull
            buffered = np.clip(required, lo, np.minimum(hi - .35, lo + .55))
            lower = np.where(active & (required > lo + .01), buffered, lo)
            if not ((lower > lo + .01).any() and (required[active] <= lower[active] + .015).all()):
                return None
            shifted = zone._replace(lo=lower)
        else:
            if plan.chiller > 10 or plan.settings[0] > 220:
                return None
            required = (1 + gain * tie) * hi - gain * pull
            buffered = np.clip(required, np.maximum(lo + .35, hi - .55), hi)
            upper = np.where(active & (required < hi - .01), buffered, hi)
            if not ((upper < hi - .01).any() and (required[active] >= upper[active] - .015).all()):
                return None
            shifted = zone._replace(hi=upper)
        new_cost, pulse, after = self.search(shifted, electric, back, mode)
        miss = np.maximum(shifted.lo - after, 0) + np.maximum(after - shifted.hi, 0)
        ratio = 1.52 if mode == 1 else 1.68
        if (miss.sum() <= .05 and pulse.settings[0] <= plan.settings[0] + 10
                and (mode == 1 or pulse.chiller <= 10) and new_cost < ratio * cost):
            return pulse
        return None

    def dispatch_reward(self, zone, electric, hour, day, now, soon, engaged, ahu):
        if not engaged or not now:
            return RewardController.dispatch_reward(self, zone, electric, hour, day, now, soon, engaged, ahu)
        drift = self.passive(zone)
        heating, cooling = self.passive_costs(zone, drift)
        off_cost = heating + cooling
        if off_cost <= 0:
            return self.off(zone)
        mode = 1 if heating >= cooling else -1
        if (zone.lo - drift).max() > .05 and (drift - zone.hi).max() > .05:
            mode = 0
        flow = self.last_flow[zone.ids]
        back = (flow * zone.temp).sum() / max(flow.sum(), 1e-9)
        cost, plan, _ = self.search(zone, electric, back, mode)
        if off_cost <= cost:
            return self.off(zone)

        remaining = max(0., self.end - hour)
        active = ~self.release[zone.ids]
        if remaining > .35 and mode:
            pulse = self.pulse(zone, electric, back, mode, active, cost, plan)
            if pulse is not None:
                return pulse
        return self.floor_reheat(zone, plan, active, drift, back, remaining) if mode == 1 else plan

    def boiler_target(self, supply, heat, active, water, outside, now, hour):
        if self.no_heat == 0 or self.prewarm > 310:
            return super().boiler_target(supply, heat, active, water, outside, now, hour)
        self.water_target = (max(310., .86 * self.water_target + .14 * 310)
                             if self.no_heat < 5 and now and self.end - hour > .55 else 310.)
        return self.water_target


Controller = PulseController
