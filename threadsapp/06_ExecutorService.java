import java.util.concurrent.*;
import java.util.List;
import java.util.ArrayList;

/**
 * CONCEPT 6: ExecutorService & Thread Pools
 * ==========================================
 * Creating a new Thread for every task is expensive (OS resource).
 * A Thread Pool reuses a fixed set of threads for many tasks.
 *
 * ExecutorService is the modern, recommended way to manage threads.
 * It separates "what to run" (Runnable/Callable) from "how to run" (pool).
 *
 * Common pool types:
 *   newFixedThreadPool(n)    — exactly n threads, queue excess tasks
 *   newCachedThreadPool()    — grows/shrinks dynamically (short-lived tasks)
 *   newSingleThreadExecutor()— one thread, tasks run sequentially
 *   newScheduledThreadPool() — schedule tasks with delay or period
 *
 * Callable vs Runnable:
 *   Runnable.run()   returns void, can't throw checked exceptions.
 *   Callable.call()  returns a value (Future<T>), can throw exceptions.
 */
public class ExecutorService_ {

    public static void main(String[] args) throws InterruptedException, ExecutionException {
        System.out.println("=== ExecutorService & Thread Pools ===\n");

        // ---- 1. Fixed Thread Pool with Runnable ----
        System.out.println("-- Fixed pool (3 threads, 6 tasks) --");
        ExecutorService pool = Executors.newFixedThreadPool(3);

        for (int i = 1; i <= 6; i++) {
            final int taskId = i;
            pool.execute(() -> {   // submit Runnable
                System.out.println("  Task " + taskId + " running on " + Thread.currentThread().getName());
                try { Thread.sleep(200); } catch (InterruptedException e) { Thread.currentThread().interrupt(); }
                System.out.println("  Task " + taskId + " done.");
            });
        }

        pool.shutdown();                        // no new tasks accepted
        pool.awaitTermination(5, TimeUnit.SECONDS);  // wait for all tasks

        // ---- 2. Callable + Future (get a result back) ----
        System.out.println("\n-- Callable + Future (parallel computation) --");
        ExecutorService calcPool = Executors.newFixedThreadPool(4);

        List<Future<Integer>> futures = new ArrayList<>();
        for (int i = 1; i <= 4; i++) {
            final int n = i * 10;
            Future<Integer> future = calcPool.submit(() -> {   // submit Callable
                Thread.sleep(300);
                return n * n;   // returns n^2
            });
            futures.add(future);
        }

        for (Future<Integer> f : futures) {
            System.out.println("  Result: " + f.get());   // blocks until result is ready
        }
        calcPool.shutdown();

        // ---- 3. ScheduledExecutorService ----
        System.out.println("\n-- ScheduledExecutorService --");
        ScheduledExecutorService scheduler = Executors.newScheduledThreadPool(1);

        // Run once after 500ms delay
        scheduler.schedule(() -> System.out.println("  [Scheduled] Runs once after 500ms delay"),
                500, TimeUnit.MILLISECONDS);

        // Run every 300ms starting after 200ms initial delay (runs 3 times)
        int[] count = {0};
        ScheduledFuture<?> periodic = scheduler.scheduleAtFixedRate(() -> {
            count[0]++;
            System.out.println("  [Periodic] Run #" + count[0]);
        }, 200, 300, TimeUnit.MILLISECONDS);

        Thread.sleep(1200);   // let periodic task run a few times
        periodic.cancel(false);
        scheduler.shutdown();
        scheduler.awaitTermination(2, TimeUnit.SECONDS);

        System.out.println("\nDone.");
    }
}
