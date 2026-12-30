/*
  Whether Dograh's chat builder is switched on. Read on the server at run time,
  like the posthog route, so docker-compose can set it without a rebuild.
*/
import { NextResponse } from 'next/server';

export async function GET() {
  return NextResponse.json({
    enabled: process.env.ENABLE_WORKFLOW_BUILDER?.toLowerCase() === 'true',
  });
}
