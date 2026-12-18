import importlib.util
import logging
import os
import subprocess
import sys
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import requests

from auth.cas_login import GENAI_BASE_URL, LoginError

logger = logging.getLogger(__name__)

DEFAULT_TECHPIE_SCRIPTS_DIR = "~/.agents/skills/shanghaitech-updates/scripts"
TECHPIE_BRIDGE_REPO = "https://github.com/nemoiwkryang/techpie-bridge"
DEFAULT_UA = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)


def _extract_jwt_from_response(resp: requests.Response) -> str | None:
    token = parse_qs(urlparse(resp.url).query).get("token", [None])[0]
    if not token:
        for hist in resp.history:
            token = parse_qs(urlparse(hist.url).query).get("token", [None])[0]
            if token:
                break
    if token and token.count(".") == 2:
        return token
    return None


def _exchange_with_tgt(tgc: str, user_agent: str) -> str | None:
    """使用严格限定作用域的 CASTGC 向 GenAI 换取 3 段式 JWT。"""
    session = requests.Session()
    session.headers["User-Agent"] = user_agent
    session.cookies.set(
        "CASTGC",
        tgc,
        domain="ids.shanghaitech.edu.cn",
        path="/authserver",
    )
    resp = session.get(
        f"{GENAI_BASE_URL}/htk/user/login",
        allow_redirects=True,
        timeout=20,
    )
    return _extract_jwt_from_response(resp)


def _load_techpie_module(scripts_dir: Path):
    module_path = scripts_dir / "techpie_session.py"
    if not module_path.is_file():
        raise LoginError(
            f"TechPie session module not found at {module_path}. "
            "The techpie token mode depends on the external techpie-bridge project "
            "(independent of this repo). To enable it:\n"
            f"  1. git clone {TECHPIE_BRIDGE_REPO}\n"
            "  2. export TECHPIE_SCRIPTS_DIR=<path-to-techpie-bridge>/scripts\n"
            "Or fall back to another GENAI_TOKEN mode: an eyJ... JWT, or "
            "student_id@password credentials."
        )
    spec = importlib.util.spec_from_file_location("techpie_session", module_path)
    if spec is None or spec.loader is None:
        raise LoginError(f"Unable to load TechPie module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _exchange_via_subprocess(scripts_dir: Path) -> str:
    """当前环境缺少 keyring 依赖时，通过系统 python3 子进程无明文换票。"""
    helper = (
        "import sys\n"
        "from urllib.parse import parse_qs, urlparse\n"
        "import requests\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "import techpie_session as tp\n"
        "def grab(tgc):\n"
        "    s = requests.Session()\n"
        "    s.headers['User-Agent'] = tp.UA\n"
        "    s.cookies.set('CASTGC', tgc, domain='ids.shanghaitech.edu.cn', path='/authserver')\n"
        "    r = s.get('https://genai.shanghaitech.edu.cn/htk/user/login', allow_redirects=True, timeout=20)\n"
        "    t = parse_qs(urlparse(r.url).query).get('token', [None])[0]\n"
        "    if not t:\n"
        "        for h in r.history:\n"
        "            t = parse_qs(urlparse(h.url).query).get('token', [None])[0]\n"
        "            if t: break\n"
        "    return t if (t and t.count('.') == 2) else None\n"
        "tok = grab(tp._tgc())\n"
        "if not tok:\n"
        "    tok = grab(tp.renew_tgt())\n"
        "if not tok:\n"
        "    raise SystemExit(2)\n"
        "print(tok)\n"
    )
    python_bin = os.environ.get("TECHPIE_PYTHON", "/usr/bin/python3")
    try:
        proc = subprocess.run(
            [python_bin, "-c", helper, str(scripts_dir)],
            capture_output=True,
            text=True,
            timeout=45,
            check=False,
        )
    except Exception as exc:
        raise LoginError(f"TechPie subprocess login failed: {type(exc).__name__}") from exc

    if proc.returncode != 0:
        raise LoginError(f"TechPie subprocess exited with code {proc.returncode}")

    token = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ""
    if token.count(".") != 2:
        raise LoginError("TechPie subprocess did not return a valid JWT")
    return token


def login_genai_via_techpie() -> str:
    """使用本机 TechPie CAS TGT 无密码登录 GenAI 并返回 JWT。"""
    scripts_dir = Path(
        os.environ.get("TECHPIE_SCRIPTS_DIR", DEFAULT_TECHPIE_SCRIPTS_DIR)
    ).expanduser()

    try:
        tp = _load_techpie_module(scripts_dir)
    except ImportError as exc:
        logger.info("Falling back to system Python for TechPie login (%s)", exc.name or exc)
        return _exchange_via_subprocess(scripts_dir)

    ua = getattr(tp, "UA", DEFAULT_UA)
    try:
        token = _exchange_with_tgt(tp._tgc(), ua)
        if token:
            logger.info("GenAI JWT obtained via TechPie CAS TGT")
            return token
        logger.info("Cached TechPie CAS TGT did not yield JWT; renewing TGT via Passkey")
        token = _exchange_with_tgt(tp.renew_tgt(), ua)
    except LoginError:
        raise
    except Exception as exc:
        raise LoginError(f"TechPie GenAI login failed: {exc}") from exc

    if not token:
        raise LoginError("TechPie GenAI login completed without returning a JWT")
    logger.info("GenAI JWT obtained after TechPie CAS TGT renewal")
    return token
