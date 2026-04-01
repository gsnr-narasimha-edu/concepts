import java.util.concurrent.*;

/**
 * CONCEPT 10: CompletableFuture (Modern Async)
 * =============================================
 * CompletableFuture (Java 8+) is the modern way to write asynchronous,
 * non-blocking code with a fluent pipeline API.
 *
 * Key ideas:
 *   supplyAsync()   — run a task asynchronously; returns a value.
 *   runAsync()      — run a task asynchronously; returns void.
 *   thenApply()     — transform the result (like map).
 *   thenAccept()    — consume the result (like forEach).
 *   thenCompose()   — chain dependent async calls (like flatMap).
 *   thenCombine()   — combine two independent futures.
 *   exceptionally() — handle exceptions in the pipeline.
 *   allOf()         — wait for ALL futures to complete.
 *   anyOf()         — wait for the FIRST future to complete.
 *
 * By default, tasks run on the common ForkJoinPool.
 * Pass a custom Executor as the second argument to control the thread pool.
 */
public class CompletableFuture_ {

    // Simulates a slow database call
    static String fetchUser(int id) throws InterruptedException {
        Thread.sleep(400);
        return "User-" + id;
    }

    // Simulates a slow API call
    static String fetchOrders(String user) throws InterruptedException {
        Thread.sleep(300);
        return "Orders[A, B, C] for " + user;
    }

    public static void main(String[] args) throws Exception {
        System.out.println("=== CompletableFuture ===\n");

        // ---- 1. Basic async task ----
        System.out.println("-- Basic supplyAsync + thenApply --");
        CompletableFuture<String> future = CompletableFuture
            .supplyAsync(() -> {
                try { return fetchUser(42); } catch (Exception e) { throw new RuntimeException(e); }
            })
            .thenApply(user -> user.toUpperCase())      // transform: String -> String
            .thenApply(user -> "Greeting: Hello, " + user);

        System.out.println("  " + future.get());  // blocks until done

        // ---- 2. Chaining dependent async calls ----
        System.out.println("\n-- thenCompose (dependent chain) --");
        long start = System.currentTimeMillis();
        CompletableFuture<String> pipeline = CompletableFuture
            .supplyAsync(() -> {
                try { return fetchUser(7); } catch (Exception e) { throw new RuntimeException(e); }
            })
            .thenCompose(user -> CompletableFuture.supplyAsync(() -> {
                try { return fetchOrders(user); } catch (Exception e) { throw new RuntimeException(e); }
            }));

        System.out.println("  " + pipeline.get());
        System.out.println("  Time (sequential): " + (System.currentTimeMillis() - start) + "ms");

        // ---- 3. Combining two independent futures in parallel ----
        System.out.println("\n-- thenCombine (parallel independent tasks) --");
        start = System.currentTimeMillis();
        CompletableFuture<String> userFuture  = CompletableFuture.supplyAsync(() -> {
            try { return fetchUser(99); } catch (Exception e) { throw new RuntimeException(e); }
        });
        CompletableFuture<String> orderFuture = CompletableFuture.supplyAsync(() -> {
            try { return "DirectOrders[X, Y]"; } catch (Exception e) { throw new RuntimeException(e); }
        });

        String combined = userFuture.thenCombine(orderFuture,
                (user, orders) -> user + " | " + orders).get();
        System.out.println("  Combined: " + combined);
        System.out.println("  Time (parallel): " + (System.currentTimeMillis() - start) + "ms  (both ran simultaneously!)");

        // ---- 4. Exception handling ----
        System.out.println("\n-- exceptionally (error handling) --");
        String result = CompletableFuture
            .supplyAsync(() -> { throw new RuntimeException("DB connection failed"); })
            .exceptionally(ex -> "Fallback value (error: " + ex.getMessage() + ")")
            .thenApply(val -> "Result: " + val)
            .get();
        System.out.println("  " + result);

        // ---- 5. allOf — wait for multiple futures ----
        System.out.println("\n-- allOf (wait for all) --");
        CompletableFuture<String> f1 = CompletableFuture.supplyAsync(() -> { try { Thread.sleep(100); } catch (Exception e) {} return "Task1"; });
        CompletableFuture<String> f2 = CompletableFuture.supplyAsync(() -> { try { Thread.sleep(200); } catch (Exception e) {} return "Task2"; });
        CompletableFuture<String> f3 = CompletableFuture.supplyAsync(() -> { try { Thread.sleep(150); } catch (Exception e) {} return "Task3"; });

        CompletableFuture.allOf(f1, f2, f3).get();
        System.out.println("  All done: " + f1.get() + ", " + f2.get() + ", " + f3.get());

        System.out.println("\nDone.");
    }
}
