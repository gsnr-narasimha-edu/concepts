/**
 * CONCEPT 9: Thread Priority & Daemon Threads
 * =============================================
 * Thread Priority:
 *   Range: 1 (MIN_PRIORITY) to 10 (MAX_PRIORITY), default 5 (NORM_PRIORITY).
 *   Higher priority = OS HINTS to the scheduler to prefer that thread.
 *   NOT a guarantee — the JVM/OS can ignore it. Don't rely on priority
 *   for correctness; use it only as a soft hint.
 *
 * Daemon Threads:
 *   A daemon thread is a background service thread (e.g., GC, logger).
 *   The JVM exits when ALL non-daemon threads finish — it does NOT wait
 *   for daemon threads to finish.
 *   Set before start(): thread.setDaemon(true)
 *
 * Thread naming:
 *   setName() makes logs and stack traces far easier to read.
 */
public class ThreadPriority {

    public static void main(String[] args) throws InterruptedException {
        System.out.println("=== Thread Priority & Daemon Threads ===\n");

        // ---- Priority ----
        System.out.println("-- Thread Priority --");
        Thread low  = new Thread(() -> {
            int count = 0;
            long end = System.currentTimeMillis() + 300;
            while (System.currentTimeMillis() < end) count++;
            System.out.println("  LOW  priority counted: " + count);
        });
        Thread high = new Thread(() -> {
            int count = 0;
            long end = System.currentTimeMillis() + 300;
            while (System.currentTimeMillis() < end) count++;
            System.out.println("  HIGH priority counted: " + count);
        });

        low.setPriority(Thread.MIN_PRIORITY);   // 1
        high.setPriority(Thread.MAX_PRIORITY);  // 10
        low.setName("LowPriority-Thread");
        high.setName("HighPriority-Thread");

        low.start();
        high.start();
        low.join();
        high.join();
        System.out.println("  (Higher-priority thread USUALLY counts more, but not guaranteed)");

        // ---- Daemon Thread ----
        System.out.println("\n-- Daemon Thread --");
        Thread daemon = new Thread(() -> {
            System.out.println("  [Daemon] Started. Will run until JVM exits.");
            try {
                while (true) {
                    System.out.println("  [Daemon] Still running...");
                    Thread.sleep(300);
                }
            } catch (InterruptedException e) {
                System.out.println("  [Daemon] Interrupted.");
            }
        });
        daemon.setDaemon(true);   // MUST be set before start()
        daemon.setName("Background-Daemon");
        daemon.start();

        // Non-daemon work
        System.out.println("  [Main] Doing work for 700ms...");
        Thread.sleep(700);
        System.out.println("  [Main] Done. JVM will exit now, killing the daemon.");
        // daemon thread is killed automatically when main thread finishes
    }
}
