"""Nav2 parameters for the TurtleBot 4 from nav2_bringup's own defaults (same Nav2 version, nothing missing), with
the few changes this robot needs. Writes the file given as argv[1]; prints what it changed."""
import sys
import yaml

src = '/opt/ros/jazzy/share/nav2_bringup/params/nav2_params.yaml'
p = yaml.safe_load(open(src))
changed = []


def find(d, key, path):
    """The dict holding key: nodes may be nested (local_costmap: local_costmap: ros__parameters:)."""
    for k in path:
        d = d.get(k) if isinstance(d, dict) else None
    if isinstance(d, dict) and 'ros__parameters' in d:
        d = d['ros__parameters']
    return d if isinstance(d, dict) and key in d else None


def put(value, key, *path):
    """Overwrite an existing parameter only: a wrong name must show up, not be created silently."""
    d = find(p, key, path)
    if d is None:
        changed.append(f'MISSING {".".join(path + (key,))}')
    else:
        d[key] = value
        changed.append(f'{".".join(path + (key,))} = {value}')


def rename(d):
    """base_footprint -> base_link everywhere: the TurtleBot 4 (and the simulator) has base_link for sure (SLAM uses it)."""
    n = 0
    for k, v in (d.items() if isinstance(d, dict) else enumerate(d) if isinstance(d, list) else ()):
        if v == 'base_footprint':
            d[k], n = 'base_link', n + 1
        else:
            n += rename(v)
    return n


changed.append(f'base_footprint -> base_link: {rename(p)} settings')
# Create 3 takes TwistStamped on /cmd_vel; plain Twist would silently never reach it. Not in the default file: added
for node in ('controller_server', 'behavior_server', 'velocity_smoother', 'collision_monitor', 'docking_server'):
    p[node]['ros__parameters']['enable_stamped_cmd_vel'] = True
for node in p:
    if 'use_sim_time' in p[node].get('ros__parameters', {}):
        p[node]['ros__parameters']['use_sim_time'] = False
for cm in ('local_costmap', 'global_costmap'):  # Create 3: 17 cm radius; our own driving keeps 20 cm
    put(0.18, 'robot_radius', cm, cm)
    put(0.35, 'inflation_radius', cm, cm, 'ros__parameters', 'inflation_layer')
# turning round without reversing takes time, and on the spot doesn't count as progress (default 10 s)
put(20.0, 'movement_time_allowance', 'controller_server', 'ros__parameters', 'progress_checker')
put(0.2, 'vx_max', 'controller_server', 'ros__parameters', 'FollowPath')  # same top speed as the robot's own driving
# never backwards: no cliff sensors at the back. All Nav2 commands (controller, recovery BackUp) pass the smoother
put(0.0, 'vx_min', 'controller_server', 'ros__parameters', 'FollowPath')
put([0.2, 0.0, 1.0], 'max_velocity', 'velocity_smoother')
put([0.0, 0.0, -1.0], 'min_velocity', 'velocity_smoother')
# over Wi-Fi the Create 3's odom TF lands ~30 ms after the scan: the shift correction (scan -> now via odom) then fails
# ("extrapolation into the future") and the monitor stops the robot for good. At 0.2 m/s the shift is < 1 cm: skip it
put(False, 'base_shift_correction', 'collision_monitor')
# the Create 3's /odom doesn't reach the PC (robot USB link only): the robot's server passes it on as /tbgui/odom
put('/tbgui/odom', 'odom_topic', 'bt_navigator', 'ros__parameters')
put('/tbgui/odom', 'odom_topic', 'velocity_smoother', 'ros__parameters')
p['controller_server']['ros__parameters']['odom_topic'] = '/tbgui/odom'  # not in the default file (default: odom)
# ...and its commands can't reach the base: the robot's server passes /tbgui/cmd_vel on while its Nav2 goal runs
put('/tbgui/cmd_vel', 'cmd_vel_out_topic', 'collision_monitor', 'ros__parameters')
put(0.5, 'transform_tolerance', 'collision_monitor')
put(2.0, 'source_timeout', 'collision_monitor')  # a Wi-Fi hiccup must not stop it (7 Hz LiDAR)
yaml.safe_dump(p, open(sys.argv[1], 'w'))
print('nav2 params:', '; '.join(changed))
if any(c.startswith('MISSING') for c in changed):
    sys.exit('nav2 params: a setting above is MISSING in this Nav2 version - fix pc/nav2_params.py')
