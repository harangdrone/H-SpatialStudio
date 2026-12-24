"""프로그램 창이 자기 화면(127.0.0.1 의 그 포트)만 열게 함 — 주소 이동 · 새 창 · 리디렉션 · 프레임 이동을 모두 검사해 다른 주소면 취소.

바깥 링크는 창 안에서 열지 않음. 설정된 웹 주소(netcfg.web_allowed — http · https 만)로 가는 것만 기본 브라우저로 넘기고, file: 등
그 밖의 것은 어디로도 넘기지 않음. pywebview 는 고치지 않고, 창이 뜬 뒤 그 창의 WebView2 · WKWebView 에 검사를 붙임.
윈도에서는 검사를 붙인 뒤에만 이 창의 SmartScreen(평판 확인)을 끔 — 이 창은 이 컴퓨터 안의 우리 화면만 띄우므로. 붙이지 못하면 끄지 않음.
"""
from __future__ import annotations

import sys
import webbrowser
from urllib.parse import urlparse

import netcfg

STATE = {"base": "", "blocked": [], "guard": None, "reputation": None, "webview": None, "test": None}


def own(url: str, base: str | None = None) -> bool:
    """이 프로그램이 띄운 화면의 주소인가 (http://127.0.0.1:<포트>/…, 또는 빈 문서)."""
    base = base or STATE["base"]
    try:
        u = urlparse(str(url))
        port = u.port
    except (TypeError, ValueError):
        return False
    if u.scheme == "about":
        return str(url).split("#")[0] in ("about:blank", "about:srcdoc")
    return u.scheme == "http" and u.hostname == "127.0.0.1" and bool(port) and f"http://127.0.0.1:{port}" == base


def outside(url: str, by_user: bool):
    """막은 주소. 사용자가 누른 링크이고 설정된 웹 주소면 기본 브라우저로, 아니면 버림."""
    url = str(url)
    STATE["blocked"] = (STATE["blocked"] + [url[:200]])[-20:]
    if by_user and netcfg.web_allowed(url):
        webbrowser.open(url)


def _guard_windows(win):
    from System import Action  # pythonnet (pywebview 가 윈도에서 쓰는 것)
    form = win.native
    control = form.browser.webview                         # pywebview: BrowserForm.browser(EdgeChrome).webview = WebView2 컨트롤

    def setup():
        core = control.CoreWebView2

        def on_nav(sender, args):                          # 주 화면 · 프레임의 모든 이동(리디렉션 포함)
            try:
                uri = str(args.Uri)
                ok = own(uri)
            except Exception:  # noqa: BLE001  — 검사가 실패하면 막는 쪽으로
                args.Cancel = True
                return
            if not ok:
                args.Cancel = True
                try:
                    outside(uri, bool(getattr(args, "IsUserInitiated", False)))
                except Exception:  # noqa: BLE001
                    pass

        def on_new_window(sender, args):                   # window.open · target=_blank — 새 창은 어느 주소든 만들지 않음
            args.Handled = True
            try:
                uri = str(args.Uri)
                if not own(uri):
                    outside(uri, bool(getattr(args, "IsUserInitiated", False)))
            except Exception:  # noqa: BLE001
                pass

        core.NavigationStarting += on_nav
        core.FrameNavigationStarting += on_nav
        core.NewWindowRequested += on_new_window
        STATE["guard"] = (on_nav, on_new_window)           # 처리기가 사라지지 않게 잡아 둠
        try:                                               # 검사를 붙인 뒤에만 끔
            core.Settings.IsReputationCheckingRequired = False
            STATE["reputation"] = "off"
        except Exception as e:  # noqa: BLE001  — 옛 WebView2 에는 이 설정이 없음: 켜진 채로 둠
            STATE["reputation"] = f"unchanged ({type(e).__name__})"

    form.Invoke(Action(setup))


def _guard_macos():
    import objc
    import WebKit
    from webview.platforms import cocoa
    cls = cocoa.BrowserView.BrowserDelegate
    original = cls.webView_decidePolicyForNavigationAction_decisionHandler_
    cancel = getattr(WebKit, "WKNavigationActionPolicyCancel", 0)
    link = getattr(WebKit, "WKNavigationTypeLinkActivated", 0)

    def decide(self, webview, action, handler):
        try:
            url = action.request().URL()
            text = str(url.absoluteString()) if url is not None else ""
            ok = own(text)
        except Exception:  # noqa: BLE001  — 검사가 실패하면 막는 쪽으로
            handler(cancel)
            return
        if ok:
            original(self, webview, action, handler)       # handler 는 원래 처리기가 한 번 부름
            return
        handler(cancel)                                    # 여기서 한 번만 — 아래에서 오류가 나도 다시 부르지 않음
        try:
            outside(text, action.navigationType() == link)
        except Exception:  # noqa: BLE001
            pass

    objc.classAddMethods(cls, [objc.selector(decide, selector=original.selector, signature=original.signature)])
    STATE["guard"] = (decide, original)


def install(webview_module, base: str):
    """webview.start() 전에 부름. 새 창 요청을 pywebview 가 브라우저로 그대로 넘기지 않게 하고(창 안 이동으로 바꿔 아래 검사에 걸리게),
    맥은 여기서, 윈도는 창이 뜬 뒤(attach) 검사를 붙임. 붙이지 못하면 예외를 그대로 올림."""
    STATE["base"] = base.rstrip("/")
    STATE["webview"] = webview_module
    webview_module.settings["OPEN_EXTERNAL_LINKS_IN_BROWSER"] = False
    if sys.platform == "darwin":
        try:
            _guard_macos()
        except Exception:
            webview_module.settings["OPEN_EXTERNAL_LINKS_IN_BROWSER"] = True   # 검사가 없으면 새 창 링크를 창 안에서 열지 않게 되돌림
            raise


def attach(win):
    """창이 처음 화면을 다 불러온 뒤 한 번 부름(윈도). 실패하면 까닭을 돌려줌 — SmartScreen 은 그대로 켜져 있음."""
    if sys.platform != "win32" or STATE["guard"]:
        return None
    try:
        _guard_windows(win)
    except Exception as e:  # noqa: BLE001
        STATE["webview"].settings["OPEN_EXTERNAL_LINKS_IN_BROWSER"] = True   # 검사가 없으면 새 창 링크를 창 안에서 열지 않게 되돌림
        return f"{type(e).__name__}: {e}"
    return None


def _source(win):
    """윈도: WebView2 가 지금 띄우고 있는 주소(CoreWebView2.Source). 다른 운영체제 · 읽지 못하면 None."""
    if sys.platform != "win32":
        return None
    try:
        from System import Action
        form = win.native
        control = form.browser.webview
        got = []
        form.Invoke(Action(lambda: got.append(str(control.CoreWebView2.Source))))     # 창의 스레드에서 읽음(검사를 붙일 때와 같은 방식)
        return got[0] if got else None
    except Exception:  # noqa: BLE001
        return None


def selftest(win):
    """시험용(환경 변수 HD_GUARD_TEST=1 일 때만 부름): 이 창에서 바깥으로 가는 여러 길을 실제로 시도해, 창 주소가 그대로이고 막은 목록에
    쌓이는지 봄. 결과는 STATE["test"] — /api/window-guard 로 읽음. example.com 은 시험용으로 예약된 주소이고, 막히면 요청이 나가지 않음."""
    import time
    base = STATE["base"]
    port = int(base.rsplit(":", 1)[1])
    steps = [
        ("direct", "location.href='https://example.com/direct'", 1),
        ("window_open", "window.open('https://example.com/open')", 0),
        ("link", "var a=document.createElement('a');a.href='https://example.com/link';document.body.appendChild(a);a.click()", 1),
        ("redirect", "location.href='/api/guard-redirect'", 1),
        ("other_port", f"location.href='http://127.0.0.1:{port + 1}/'", 1),
        ("localhost_name", f"location.href='http://localhost:{port}/'", 1),
        ("frame", "var f=document.createElement('iframe');f.src='https://example.com/frame';document.body.appendChild(f)", 1),
        ("frame_in_frame", "var g=document.createElement('iframe');g.srcdoc='<iframe src=\\'https://example.com/inner\\'></iframe>';document.body.appendChild(g)", 1),
        ("file", "location.href='file:///C:/Windows/win.ini'", 0),
    ]
    out, ok = {}, True
    time.sleep(2)
    for name, js, want in steps:
        n0 = len(STATE["blocked"])
        try:
            win.evaluate_js(js)
        except Exception as e:  # noqa: BLE001
            out[name + "_error"] = str(e)[:120]
        time.sleep(1.5)
        # 창이 그대로인지는 화면 안에서 읽은 주소와 WebView2 의 주소로 봄. pywebview 의 get_current_url 은 막힌 이동 뒤에
        # 실제 화면과 다른 값을 줄 수 있어(창 요청을 load_url 로 바꾸며 적어 둔 값) 기록만 함
        try:
            href = str(win.evaluate_js("location.href"))
        except Exception as e:  # noqa: BLE001
            href = f"? {e}"
        src = _source(win)
        try:
            url = str(win.get_current_url())
        except Exception as e:  # noqa: BLE001
            url = f"? {e}"
        src_ok = (own(src) and not src.startswith("about:")) if src is not None else sys.platform != "win32"   # 윈도에서 못 읽으면 통과로 보지 않음
        stayed = own(href) and not href.startswith("about:") and src_ok
        new = len(STATE["blocked"]) - n0
        good = stayed and new >= want
        ok = ok and good
        out[name] = {"ok": good, "stayed": stayed, "blocked": new, "href": href[:120], "source": (src or "")[:120], "url": url[:120]}
    out["pass"] = ok and bool(STATE["guard"])
    STATE["test"] = out
