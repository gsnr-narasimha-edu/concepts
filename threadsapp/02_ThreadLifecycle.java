/**
 * CONCEPT 2: Thread Lifecycle
 * ===========================
 * A thread passes through these states:
 *
 *   NEW ──► RUNNABLE ──► RUNNING ──► TERMINATED
 *                  ▲          │
 *                  │          ▼
 *               BLOCKED / WAITING / TIMED_WAITING
 *
 *  NEW           : Thread object created but start() not called yet.
 *  RUNNABLE      : start() called; waiting for CPU scheduler to pick it up.
 *  BLOCKED       : Waiting to acquire a monitor lock (synchronized block).
 *  WAITING       : Waiting indefinitely (wait(), join() with no timeout).
 *  TIMED_WAITING : Waiting for a specified time (sleep(), join(ms), wait(ms)).
 *  TERMINATED    : run() has finished.
 */
public class ThreadLifecycle {

    static Object lock = new Object();

    public static void main(String[] args) throws InterruptedException {
        System.out.println("=== Thread Lifecycle ===\n");

        // ---- NEW state ----
        Thread t = new Thread(() -> {
            try {
                // TIMED_WAITING state
                Thread.sleep(500);

                // WAITING state (waiting on lock)
                synchronized (lock) {
                    lock.wait(200);
                }
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
            }
        });

        System.out.println("State after creation  : " + t.getState());  // NEW

        t.start();
        Thread.sleep(50);  // give t time to start and hit sleep()
        System.out.println("State during sleep    : " + t.getState());  // TIMED_WAITING

        t.join();
        System.out.println("State after finish    : " + t.getState());  // TERMINATED

        // ---- Demonstrate BLOCKED ----
        System.out.println("\n-- BLOCKED demo --");
        Thread holder = new Thread(() -> {
            synchronized (lock) {
                try { Thread.sleep(400); } catch (InterruptedException e) { Thread.currentThread().interrupt(); }
            }
        });
        Thread waiter = new Thread(() -> {
            synchronized (lock) { /* will block until holder releases */ }
        });

        holder.start();
        Thread.sleep(50);   // holder is inside the synchronized block
        waiter.start();
        Thread.sleep(50);   // waiter tries to enter — it's BLOCKED

        System.out.println("Holder state : " + holder.getState());  // TIMED_WAITING (sleeping inside lock)
        System.out.println("Waiter state : " + waiter.getState());  // BLOCKED

        holder.join();
        waiter.join();
        System.out.println("Both done.");
    }
}
