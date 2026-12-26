import { createFileRoute, redirect, stripSearchParams } from '@tanstack/react-router'
import { RecommendPage } from '../features/recommend/RecommendPage'
import { defaultSearch, recommendSearchSchema } from '../features/recommend/filters'
import { leavesTopPlaysOut } from '../features/recommend/topPlays'

export const Route = createFileRoute('/recommendations')({
  validateSearch: recommendSearchSchema,
  search: {
    middlewares: [stripSearchParams(defaultSearch)],
  },
  // Only on arrival, and a group in the URL wins over the remembered choice.
  beforeLoad: ({ search, cause }) => {
    if (cause === 'enter' && search.group === defaultSearch.group && leavesTopPlaysOut()) {
      throw redirect({ to: '/recommendations', search: { ...search, group: 'none' }, replace: true })
    }
  },
  component: RecommendPage,
})
