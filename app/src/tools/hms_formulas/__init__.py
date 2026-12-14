"""Pure stdlib 0B Hoàng Minh Sơn (2006) textbook formulas (zero ML/network/eval/exec)."""
from .access_and_phy import (
    CAN_SPEED_DISTANCE_TABLE,
    calc_csma_ca,
    calc_csma_cd,
    calc_propagation_and_bit_time,
    calc_rs485_and_mbp_electrical,
)
from .error_control import (
    calc_bit_stuffing,
    calc_crc,
    calc_data_efficiency,
    calc_mtbf,
    calc_parity_and_hamming,
)
from .safe_math import safe_eval_math
from .timing import calc_frame_and_bus_timing
