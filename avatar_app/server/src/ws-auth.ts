import { verifyWebSocketTicket } from "./ws-ticket";

interface AuthorizedSession {
  sessionId: string;
  studentId: string;
}

type SessionLookup<T extends AuthorizedSession> =
  (sessionId: string) => T | undefined;

export function authorizeWebSocket<T extends AuthorizedSession>(
  requestUrl: string | undefined,
  getSession: SessionLookup<T>,
):
  | { status: 200; session: T }
  | { status: 401 | 404 } {

  let url: URL;

  try {
    url = new URL(requestUrl ?? "", "http://localhost");
  } catch {
    return { status: 404 };
  }

  const match = /^\/ws\/([A-Za-z0-9_-]+)$/.exec(url.pathname);
  const sessionId = match?.[1];

  if (!sessionId) {
    return { status: 404 };
  }

  const session = getSession(sessionId);

  if (!session) {
    return { status: 404 };
  }

  const ticket = url.searchParams.get("ticket") ?? undefined;

  if (!verifyWebSocketTicket(
    ticket,
    session.sessionId,
    session.studentId,
  )) {
    return { status: 401 };
  }

  return { status: 200, session };
}
