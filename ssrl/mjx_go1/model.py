"""Загрузка Go1 MJCF в MuJoCo и перевод модели в MJX.

Визуальные mesh-геомы отбрасываются: столкновения идут по сфере стопы,
капсулам и плоскости пола. Так MJX на GPU Colab не требует STL.
"""

from pathlib import Path
import inspect
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from jax import numpy as jp


# Стоячая поза из brax custom numeric в go1.xml (свободный сустав + 12 шарниров).
INIT_Q = np.array([
    0.0, 0.0, 0.34, 1.0, 0.0, 0.0, 0.0,
    -0.01014303, 0.7180088, -1.4360176,
    0.01014303, 0.7180088, -1.4360176,
    -0.01014303, 0.7180088, -1.4360176,
    0.01014303, 0.7180088, -1.4360176,
], dtype=np.float64)

XML_PATH = (Path(__file__).resolve().parents[1]
            / 'brax' / 'robots' / 'go1' / 'xml' / 'go1.xml')


def collision_xml(sim_dt: float) -> str:
    """MJCF только с примитивами столкновений и шагом sim_dt."""
    root = ET.fromstring(XML_PATH.read_text(encoding='utf-8'))
    for parent in root.iter():
        for child in list(parent):
            if child.tag == 'mesh':
                parent.remove(child)
            elif child.tag == 'geom' and (
                    child.get('type') == 'mesh' or child.get('mesh') is not None):
                parent.remove(child)
    compiler = root.find('compiler')
    if compiler is not None and 'meshdir' in compiler.attrib:
        del compiler.attrib['meshdir']
    option = root.find('option')
    if option is None:
        option = ET.Element('option')
        root.insert(0, option)
    option.set('timestep', f'{sim_dt:.8f}')
    option.set('integrator', 'Euler')
    option.set('iterations', '4')
    option.set('ls_iterations', '6')
    option.set('cone', 'pyramidal')
    option.set('jacobian', 'dense')
    return ET.tostring(root, encoding='unicode')


def load_mujoco(sim_dt: float, friction: float, solref_time: float,
                solref_dampratio: float, damping_scale: float,
                mass_scale: float) -> mujoco.MjModel:
    """Собирает MjModel и записывает трение, solref, масштаб и qpos0."""
    model = mujoco.MjModel.from_xml_string(collision_xml(sim_dt))
    model.opt.timestep = sim_dt
    model.opt.integrator = mujoco.mjtIntegrator.mjINT_EULER
    model.opt.jacobian = mujoco.mjtJacobian.mjJAC_DENSE
    model.opt.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
    model.geom_friction[:, 0] = friction
    model.geom_solref[:, 0] = solref_time
    model.geom_solref[:, 1] = solref_dampratio
    model.dof_damping[:] *= damping_scale
    model.body_mass[1:] *= mass_scale
    model.body_inertia[1:] *= mass_scale
    if model.nq != INIT_Q.shape[0]:
        raise RuntimeError(
            f'Ожидался nq={INIT_Q.shape[0]}, у модели nq={model.nq}')
    model.qpos0[:] = INIT_Q
    # Стоячая поза из XML опускает сферы стоп под пол. Поднимаем корпус,
    # чтобы нижняя точка стопы лежала на плоскости с проникновением 0.5 мм.
    data = mujoco.MjData(model)
    data.qpos[:] = model.qpos0
    mujoco.mj_forward(model, data)
    bottoms = []
    for i in range(model.ngeom):
        if model.geom_conaffinity[i] == 0:
            continue
        if int(model.geom_type[i]) == int(mujoco.mjtGeom.mjGEOM_SPHERE):
            bottoms.append(data.geom_xpos[i, 2] - model.geom_size[i, 0])
    if bottoms:
        model.qpos0[2] += -min(bottoms) - 0.0005
    return model


def load_mjx(model: mujoco.MjModel):
    """Кладёт модель в MJX (реализация jax) и создаёт шаблон MjData."""
    from mjx_go1.compat import ensure_mjx_importable
    ensure_mjx_importable()
    try:
        from mujoco import mjx
    except ImportError as exc:
        raise ImportError(
            'Пакет mujoco-mjx не установлен. '
            'pip install "mujoco-mjx==' + mujoco.__version__ + '"'
        ) from exc
    import jax
    device = jax.devices()[0]
    # impl и device вместе: иначе MJX 3.13 вызывает jax.extend.backend.backends,
    # которого нет в JAX 0.4.30.
    try:
        mx = mjx.put_model(model, impl='jax', device=device)
    except TypeError:
        mx = mjx.put_model(model)

    data_sig = inspect.signature(mjx.make_data)
    data_kwargs = {}
    if 'impl' in data_sig.parameters:
        data_kwargs['impl'] = 'jax'
    if 'device' in data_sig.parameters:
        data_kwargs['device'] = device
    if 'njmax' in data_sig.parameters:
        data_kwargs['njmax'] = 256
    dx = mjx.make_data(mx, **data_kwargs)
    return mjx, mx, dx


def init_q() -> jp.ndarray:
    return jp.asarray(INIT_Q)
