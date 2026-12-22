"""Ask Render to deploy the latest commit: python ci/deploy_render.py

Reads the service's deploy hook from RENDER_DEPLOY_HOOK_URL. The hook URL
is a secret, so it is never printed.
"""

import os
import sys
import urllib.error
import urllib.request


def main():
    hook_url = os.environ.get("RENDER_DEPLOY_HOOK_URL", "").strip()

    if not hook_url:
        print(
            "RENDER_DEPLOY_HOOK_URL is not set.\n"
            "Add it in GitLab under Settings > CI/CD > Variables, using the "
            "deploy hook from the Render dashboard (service > Settings > "
            "Deploy Hook). If the variable is marked Protected, the branch "
            "being deployed must be protected too.",
            file=sys.stderr,
        )
        return 1

    if not hook_url.startswith("https://"):
        print("RENDER_DEPLOY_HOOK_URL must be an https:// URL.", file=sys.stderr)
        return 1

    request = urllib.request.Request(hook_url, method="POST")

    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            status = response.status
            body = response.read().decode("utf-8", "replace").strip()
    except urllib.error.HTTPError as error:
        print(f"Render refused the deploy: HTTP {error.code}", file=sys.stderr)
        return 1
    except (urllib.error.URLError, TimeoutError) as error:
        reason = getattr(error, "reason", error)
        print(f"Could not reach Render: {reason}", file=sys.stderr)
        return 1

    print(f"Render accepted the deploy (HTTP {status}).")
    if body:
        print(body)  # e.g. {"deploy":{"id":"dep-..."}}

    return 0


if __name__ == "__main__":
    sys.exit(main())
