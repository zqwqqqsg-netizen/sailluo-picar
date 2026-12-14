#!/usr/bin/env python3
"""picar 四轮麦克纳姆驱动库（2026-12-12 准备，未上车验证电机方向细节）。

已实测事实（用户 2026-12-12 面板测试）：
- PCA9685 通道对驱动：0+1=左前（双满前进）、4+5=右前（双满向后）、6+7=左后（双满向后）
- 2+3=右后，板载驱动无输出（已坏）；电机本体完好，改外接 TB6612 模块（GPIO 驱动）
- 9=云台俯仰、10=云台左右

未验证、需上车标定的：
- 通道对反转方式：本库默认 'swap' 模式（正转双通道同占空比，反转交换两通道占空比），
  另备 'single' 模式（正转只A、反转只B）。用 calibrate.py 架空车轮逐轮确认后改 REVERSE_MODE。
- 外接 TB6612 的 GPIO 号：暂定 BCM18=PWM、23=IN1、24=IN2（对应板上 G18/G23/G24 排针），接线后核对。

三轮模式：右后无动力时，前进会斜跑。THREE_WHEEL_TRIM 给右前/左后加反向修正量，
数值需实车微调（先 0.15 起步）。
"""
import math

# 每轮: (通道A, 通道B, 极性) 极性 +1=双满为前进, -1=双满为向后(需反相)
WHEELS_PCA = {
    "LF": (0, 1, +1),
    "RF": (4, 5, -1),
    "LR": (6, 7, -1),
}
# 外接 TB6612（右后轮）：BCM 编号
RR_GPIO = {"pwm": 18, "in1": 23, "in2": 24}
REVERSE_MODE = "swap"          # 'swap' | 'single'，标定后定
THREE_WHEEL_TRIM = 0.15       # 三轮前进防斜修正，实车微调
MAX_DUTY = 4095


def mecanum_mix(vx, vy, omega):
    """vx 前后(+前) vy 左右(+右) omega 旋转(+逆时针)，均 -1..1。
    返回 {轮: -1..1}。标准 X 型麦克纳姆混控。"""
    lf = vx - vy - omega
    rf = vx + vy + omega
    lr = vx + vy - omega
    rr = vx - vy + omega
    m = max(1.0, abs(lf), abs(rf), abs(lr), abs(rr))
    return {"LF": lf / m, "RF": rf / m, "LR": lr / m, "RR": rr / m}


def three_wheel_compensate(cmds, trim=THREE_WHEEL_TRIM):
    """右后无动力时：前进分量会让车向右后缺口方向斜跑。
    给 RF/LR 按前进量加差速修正抵消偏航，RR 置 0。trim 需实车标定。"""
    out = dict(cmds)
    fwd = (cmds["LF"] + cmds["RF"]) / 2.0
    out["RF"] = max(-1.0, min(1.0, cmds["RF"] + trim * fwd))
    out["LR"] = max(-1.0, min(1.0, cmds["LR"] - trim * fwd))
    out["RR"] = 0.0
    return out


def pair_values(speed, polarity, mode=REVERSE_MODE):
    """把 -1..1 轮速换成通道对 (A,B) 的 PCA 占空比 0..4095。"""
    s = max(-1.0, min(1.0, speed)) * polarity
    d = int(abs(s) * MAX_DUTY)
    if s >= 0:
        return (d, d) if mode == "swap" else (d, 0)
    return (0, d) if mode == "swap" else (0, d)


class Car:
    """上车后使用；构造时才碰硬件，selftest 不构造。"""
    def __init__(self, three_wheel=True):
        import smbus
        self.bus = smbus.SMBus(1)
        self.addr = 0x40
        self.three_wheel = three_wheel
        self._init_pca()
        self._init_rr_gpio()

    def _init_pca(self):
        self.bus.write_byte_data(self.addr, 0x00, 0x10)
        self.bus.write_byte_data(self.addr, 0xFE, 121)  # ~50Hz，与面板一致
        self.bus.write_byte_data(self.addr, 0x00, 0x20)

    def _init_rr_gpio(self):
        try:
            import RPi.GPIO as GPIO
            GPIO.setmode(GPIO.BCM)
            GPIO.setup(RR_GPIO["in1"], GPIO.OUT)
            GPIO.setup(RR_GPIO["in2"], GPIO.OUT)
            GPIO.setup(RR_GPIO["pwm"], GPIO.OUT)
            self._pwm = GPIO.PWM(RR_GPIO["pwm"], 1000)
            self._pwm.start(0)
            self._gpio = GPIO
        except Exception:
            self._gpio = None  # TB6612 未接时三轮模式照常

    def _set_pwm(self, ch, off):
        self.bus.write_byte_data(self.addr, 0x06 + 4 * ch, 0)
        self.bus.write_byte_data(self.addr, 0x07 + 4 * ch, 0)
        self.bus.write_byte_data(self.addr, 0x08 + 4 * ch, off & 0xFF)
        self.bus.write_byte_data(self.addr, 0x09 + 4 * ch, (off >> 8) & 0xFF)

    def _drive_rr(self, speed):
        if self._gpio is None:
            return
        g = self._gpio
        g.output(RR_GPIO["in1"], speed > 0)
        g.output(RR_GPIO["in2"], speed < 0)
        self._pwm.ChangeDutyCycle(abs(speed) * 100)

    def drive(self, vx, vy, omega):
        cmds = mecanum_mix(vx, vy, omega)
        if self.three_wheel:
            cmds = three_wheel_compensate(cmds)
        for name, (a, b, pol) in WHEELS_PCA.items():
            va, vb = pair_values(cmds[name], pol)
            self._set_pwm(a, va)
            self._set_pwm(b, vb)
        self._drive_rr(cmds["RR"])

    def stop(self):
        for a, b, _ in WHEELS_PCA.values():
            self._set_pwm(a, 0)
            self._set_pwm(b, 0)
        self._drive_rr(0)


def selftest():
    f = mecanum_mix(1, 0, 0)
    assert all(abs(v - 1) < 1e-9 for v in f.values()), f
    r = mecanum_mix(0, 1, 0)  # 右移：LF/RR 反、RF/LR 正
    assert r["LF"] < 0 and r["RR"] < 0 and r["RF"] > 0 and r["LR"] > 0, r
    rot = mecanum_mix(0, 0, 1)
    assert rot["LF"] < 0 and rot["LR"] < 0 and rot["RF"] > 0 and rot["RR"] > 0, rot
    c = three_wheel_compensate(f)
    assert c["RR"] == 0 and c["RF"] > c["LR"], c
    assert pair_values(1, +1) == (MAX_DUTY, MAX_DUTY)
    assert pair_values(-1, +1)[0] == 0
    assert pair_values(1, -1)[0] == 0  # 极性反相：前进命令走反转通道
    print("selftest OK:", f, r, c)


if __name__ == "__main__":
    selftest()
