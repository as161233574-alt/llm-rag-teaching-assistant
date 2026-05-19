import { test, expect } from '@playwright/test';

test.describe('All Pages Load', () => {
  test('Home page loads without console errors', async ({ page }) => {
    const errors: string[] = [];
    page.on('console', msg => { if (msg.type() === 'error') errors.push(msg.text()); });
    page.on('pageerror', err => errors.push(err.message));

    await page.goto('/');
    await page.waitForLoadState('networkidle');

    await expect(page.locator('.hero-title')).toBeVisible();
    await expect(page.locator('.status-banner')).toBeVisible();

    const criticalErrors = errors.filter(e => !e.includes('ERR_CONNECTION_REFUSED') && !e.includes('502'));
    expect(criticalErrors).toHaveLength(0);
  });

  test('Chat page loads without console errors', async ({ page }) => {
    const errors: string[] = [];
    page.on('console', msg => { if (msg.type() === 'error') errors.push(msg.text()); });
    page.on('pageerror', err => errors.push(err.message));

    await page.goto('/chat');
    await page.waitForLoadState('networkidle');

    await expect(page.locator('.page-empty')).toBeVisible();
    await expect(page.locator('.page-empty-title')).toContainText('智能体助教');

    const criticalErrors = errors.filter(e => !e.includes('ERR_CONNECTION_REFUSED') && !e.includes('502'));
    expect(criticalErrors).toHaveLength(0);
  });

  test('Knowledge page loads without console errors', async ({ page }) => {
    const errors: string[] = [];
    page.on('console', msg => { if (msg.type() === 'error') errors.push(msg.text()); });
    page.on('pageerror', err => errors.push(err.message));

    await page.goto('/knowledge');
    await page.waitForLoadState('networkidle');

    const metricCards = page.locator('.metric-card');
    await expect(metricCards.first()).toBeVisible();
    expect(await metricCards.count()).toBeGreaterThanOrEqual(3);

    const criticalErrors = errors.filter(e => !e.includes('ERR_CONNECTION_REFUSED') && !e.includes('502'));
    expect(criticalErrors).toHaveLength(0);
  });

  test('Settings page loads without console errors', async ({ page }) => {
    const errors: string[] = [];
    page.on('console', msg => { if (msg.type() === 'error') errors.push(msg.text()); });
    page.on('pageerror', err => errors.push(err.message));

    await page.goto('/settings');
    await page.waitForLoadState('networkidle');

    const cards = page.locator('.card');
    expect(await cards.count()).toBeGreaterThanOrEqual(3);

    const criticalErrors = errors.filter(e => !e.includes('ERR_CONNECTION_REFUSED') && !e.includes('502'));
    expect(criticalErrors).toHaveLength(0);
  });
});
