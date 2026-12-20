import logging
from gym.envs.registration import register

logger = logging.getLogger(__name__)

register(
    id='UR5eFriteEnvComplete-v0',
    entry_point='gym_ur5e_frite.envs:UR5eFriteEnvComplete',
    kwargs={'database': None, 'json_decoder' : None, 'env_pybullet': None, 'gui': None, 'env_rank': None}
)

register(
    id='UR5eFriteEnvRotationGripper-v0',
    entry_point='gym_ur5e_frite.envs:UR5eFriteEnvRotationGripper',
    kwargs={'database': None, 'json_decoder' : None, 'env_rank': None}
)
