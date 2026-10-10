"""Process-separated rollout phase: a fresh engine on this host's chips, loaded from the step's weights."""
import sys
from common import *
from rollout import Engine
step=int(sys.argv[1]);worker=int(os.environ['GRPO_WORKER']);p=config();state=api('/state')
Engine(p,state['weights'],step,worker).run(step)
os._exit(0)
