import { useEffect, useState } from "react";
import { getProgressStore, getServerStore } from "../lib/progress";
import { pagePath } from "../lib/paths";
import { getSiteConfig } from "../lib/siteConfig";

export const NOTICE = "Your progress and quiz answers on this site are visible to your instructor.";
export const UNSAVED =
  "Some progress is not saved yet. It will be sent when the connection returns.";

/** Shown on every page when instructor tracking is on. Renders nothing otherwise. */
export default function TrackingNotice() {
  const [tracking, setTracking] = useState(false);
  const [pending, setPending] = useState(0);
  const [instructor, setInstructor] = useState(false);

  useEffect(() => {
    let active = true;
    let unsubscribe = () => {};
    getSiteConfig().then(async ({ trackingEnabled }) => {
      if (!active || !trackingEnabled) return;
      setTracking(true);
      fetch("/api/me", { headers: { Accept: "application/json" } })
        .then((response) => (response.ok ? response.json() : null))
        .then((me) => active && setInstructor(me?.is_instructor === true))
        .catch(() => {});
      // Loading makes the shared store pick the server, and sends any saves left from earlier.
      await getProgressStore().load();
      const store = getServerStore();
      if (!active || !store) return;
      setPending(store.pendingCount());
      unsubscribe = store.subscribePending(setPending);
    });
    return () => {
      active = false;
      unsubscribe();
    };
  }, []);

  if (!tracking) return null;
  return (
    <div className="tracking-notice">
      <p>{NOTICE}</p>
      {instructor && (
        <p>
          <a href={pagePath("/instructor/")}>Instructor view</a>
        </p>
      )}
      <p role="status" className="tracking-unsaved">
        {pending > 0 ? UNSAVED : ""}
      </p>
    </div>
  );
}
